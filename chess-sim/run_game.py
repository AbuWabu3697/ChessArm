"""Run shared manipulation plans in MuJoCo, with optional interactive viewing."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import shutil
import time

import chess
import chess.engine
from checkmate.plan import plan
from scene import GRAVES
from sim_arm import SimArm


def checked_plan(board, move, arm, slot):
    """Validate the entire move against physical inventory before moving a piece."""
    steps = plan(board, move, slot)
    inventory = dict(arm.at)
    for step in steps:
        body = inventory.pop(step.pick, None)
        if not body or body.split("_")[0] != step.piece:
            raise ValueError(f"Missing {step.piece} at {step.pick}. Only one spare queen per side.")
        if step.place in inventory:
            raise ValueError(f"{step.place} occupied")
        if step.place.startswith("grave:") and int(step.place[6:]) >= len(GRAVES):
            raise ValueError("Capture trays full")
        inventory[step.place] = body
    return steps


def run(args, stack):
    board = chess.Board(args.fen)
    if not board.is_valid():
        raise ValueError("Invalid starting position")
    arm = SimArm(board)
    arm.connect()
    stack.callback(arm.disconnect)
    if args.record:
        import imageio.v2 as imageio
        from cpu_preview import Preview
        renderer = Preview(arm.model, height=336, width=448)
        writer = stack.enter_context(imageio.get_writer(str(args.record), fps=12))
        next_frame = arm.data.time
        def capture():
            nonlocal next_frame
            if arm.data.time >= next_frame:
                renderer.update_scene(arm.data, "side")
                writer.append_data(renderer.render())
                next_frame += 1/12
        arm.arm.on_step = capture
        print(f"Recording to {args.record.resolve()}", flush=True)
    if args.view:
        import mujoco.viewer
        view = stack.enter_context(mujoco.viewer.launch_passive(arm.model, arm.data))
        view.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        view.cam.fixedcamid = arm.model.camera("side").id
        def sync():
            if not view.is_running():
                raise KeyboardInterrupt
            if round(arm.data.time / arm.model.opt.timestep) % 8 == 0:
                view.sync()
                time.sleep(8 * arm.model.opt.timestep)
        arm.arm.on_step = sync
        view.sync()
    script = args.moves.split() if args.moves else []
    if not script:
        engine = stack.enter_context(chess.engine.SimpleEngine.popen_uci(args.stockfish))
        print(engine.id["name"], flush=True)
    graves = transfers = 0
    for turn in range(args.max_moves):
        if board.is_game_over(claim_draw=True):
            break
        if script:
            move = board.parse_uci(script[turn])
        elif args.human and board.turn == chess.WHITE:
            print(board)
            raw = input("White (e4, e2e4, legal or quit) > ").strip()
            while True:
                if raw in ("quit", "q"):
                    return
                try:
                    move = board.parse_san(raw)
                    if board.is_legal(move):
                        checked_plan(board, move, arm, graves)
                        break
                except ValueError as error:
                    if raw != "legal":
                        print(error)
                print("Legal moves:", " ".join(board.san(m) for m in board.legal_moves))
                raw = input("White > ").strip()
        else:
            move = engine.play(board, chess.engine.Limit(time=.1)).move
        steps = checked_plan(board, move, arm, graves)
        print(f"{turn+1}. {board.san(move)} ({move})", flush=True)
        for step in steps:
            print(f"   {step.piece}  {step.pick} -> {step.place}", flush=True)
            result = arm.do(step)
            if not result.ok:
                arm.stop()
                raise RuntimeError(result.reason)
            print(f"   {arm.last[0]:.2f} mm off, {arm.last[1]:.2f} degrees lean", flush=True)
            transfers += 1
            graves += step.place.startswith("grave:")
            bad = arm.disturbed()
            if bad:
                arm.stop()
                raise RuntimeError(", ".join(bad))
        board.push(move)
        if script and turn + 1 == len(script):
            break
    arm.park()
    if bad := arm.disturbed():
        raise RuntimeError(", ".join(bad))
    print(board)
    print(f"{len(board.move_stack)} plies, {transfers} transfers verified. Result {board.result(claim_draw=True)}")
    if args.view:
        print("Close the viewer to finish.")
        while view.is_running():
            view.sync()
            time.sleep(.03)


if __name__ == "__main__":
    local = Path(__file__).resolve().parents[1] / ".venv/bin/stockfish"
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--view", action="store_true")
    output.add_argument("--record", type=Path, help="Save a CPU-rendered MP4 in chess-sim")
    
    parser.add_argument("--stockfish", default=str(local) if local.exists() else shutil.which("stockfish"))
    parser.add_argument("--max-moves", type=int, default=400, help="Number of individual turns")
    parser.add_argument("--fen", default=chess.STARTING_FEN)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--human", action="store_true")
    modes.add_argument("--moves", help="Space-separated UCI moves")
    args = parser.parse_args()
    if args.record and (args.record.suffix.lower() != ".mp4" or args.record.exists()):
        parser.error("Use a new .mp4 filename to avoid overwriting recordings")
    if args.max_moves < 1 or (args.moves is not None and not args.moves.strip()):
        parser.error("Enter a positive move limit and a nonempty script")
    if not args.moves and not args.stockfish:
        parser.error("Specify --stockfish PATH")
    try:
        with ExitStack() as stack:
            run(args, stack)
    except (EOFError, KeyboardInterrupt):
        print("Stopped.")
    except (ValueError, RuntimeError, OSError, chess.engine.EngineError) as exc:
        raise SystemExit(f"Simulation stopped: {exc}")
