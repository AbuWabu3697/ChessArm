"""Play White by placing pieces in MuJoCo. Confirm both sides from RGB."""
import argparse
import shutil
import sys

import chess
import chess.engine
import mujoco

from .camera import SIM, SimCamera
from .grasp import targets
from .localize import BoardUncertain, load, recognize
from .scan import interpret, overlay

sys.path.insert(0, str(SIM))
from run_game import checked_plan
from scene import BOARD_TOP, place_xy
from sim_arm import SimArm


def place_by_hand(arm, steps):
    """Emulate lifting and placing by setting only the moved bodies' free joints."""
    for step in steps:
        name = arm.at.pop(step.pick)
        joint = arm.model.body(name).jntadr[0]
        q = arm.model.jnt_qposadr[joint]
        v = arm.model.jnt_dofadr[joint]
        xy = place_xy(step.place)
        arm.data.qpos[q:q+7] = [*xy, BOARD_TOP + .001, 1, 0, 0, 0]
        arm.data.qvel[v:v+6] = 0
        arm.at[step.place] = name
        arm.home_xy[name] = xy
    mujoco.mj_step(arm.model, arm.data, 100)


def observe(models, rgb, previous):
    """The observer receives neither user input nor simulator metadata."""
    _, quad, _, probs = recognize(models, rgb)
    result = interpret(probs, previous)
    uci = result["suggestion"]
    if not uci:
        # The only available spare is a queen. Require visual evidence for it.
        candidates = [previous.parse_uci(u) for u in result["candidates"]]
        if len(candidates) == 4 and all(m.promotion for m in candidates):
            queen = next(m for m in candidates if m.promotion == chess.QUEEN)
            sq = chess.square_name(queen.to_square)
            if (result["pieces"][sq] == ("Q" if previous.turn else "q")
                    and result["confidence"][sq] >= .8
                    and result["occupancy_floor"] >= .8):
                uci = queen.uci()
    return uci, overlay(rgb, quad)


class Game:
    def __init__(self, engine, models, publish=lambda game, message: None, fen=chess.STARTING_FEN):
        self.engine, self.models, self.publish = engine, models, publish
        self.board = chess.Board(fen)
        if not self.board.is_valid() or self.board.turn != chess.WHITE:
            raise ValueError("Start with a valid White-to-move position")
        self.arm = SimArm(self.board)
        self.arm.connect()
        self.camera = SimCamera(self.arm.model, self.arm.data)
        self.last_targets = []
        self.grasps = []
        self.graves = 0
        self.pending = None
        self.grid = None
        self.phase = "ready"
        self.message = "Your move"

    def close(self):
        self.camera.close()
        self.arm.disconnect()

    def status(self, phase, message):
        self.phase, self.message = phase, message
        self.publish(self, message)

    def execute(self, move):
        if self.pending or self.phase not in ("ready", "thinking"):
            raise RuntimeError("Resolve the previous move first")
        steps = checked_plan(self.board, move, self.arm, self.graves)
        self.pending = move
        self.grid = None
        if self.board.turn == chess.WHITE:
            self.status("placing", "Placing White's move")
            place_by_hand(self.arm, steps)
        else:
            self.grasps = []
            self.last_targets = []
            self.status("targeting", "Locating pickup points")
            try:
                picks = targets(self.models[0], self.camera.read(), steps, place_xy)
            except BoardUncertain as error:
                self.status("blocked", f"Pickup paused · {error}")
                return
            self.last_targets = picks
            for step, (src, goal, score) in zip(steps, picks):
                self.grasps.append(f"{step.pick} → {step.place} · X {src[0]*1000:.1f}  "
                                   f"Y {src[1]*1000:.1f} mm · fit {score:.2f}")
                self.status("moving", f"Arm playing {self.board.san(move)}")
                result = self.arm.do(step, targets=(src, goal))
                if not result.ok:
                    self.arm.stop()
                    raise RuntimeError(result.reason)
                if bad := self.arm.disturbed():
                    self.arm.stop()
                    raise RuntimeError(", ".join(bad))
            self.arm.park()
        if bad := self.arm.disturbed():
            self.arm.stop()
            raise RuntimeError(", ".join(bad))
        self.verify()

    def verify(self):
        if self.pending is None or self.phase not in ("placing", "moving", "paused"):
            raise ValueError("No completed transfer to scan")
        self.status("scanning", "Checking the overhead image")
        rgb = self.camera.read()
        self.grid = rgb[:, :, ::-1]
        try:
            detected, self.grid = observe(self.models, rgb, self.board.copy())
        except BoardUncertain as error:
            self.status("paused", f"Camera uncertain · {error}")
            return
        # Compare only after independent recognition. Never substitute the request.
        if detected != self.pending.uci():
            self.status("paused", f"Camera saw {detected or 'no confident move'} · position held")
            return
        move = self.board.parse_uci(detected)
        self.graves += int(self.board.is_capture(move)) + int(bool(move.promotion))
        self.board.push(move)
        self.pending = None
        print(f"{self.board.ply()} verified {move}", flush=True)
        if self.board.is_game_over(claim_draw=True):
            self.status("over", f"Game over · {self.board.result(claim_draw=True)}")
        elif self.board.turn == chess.BLACK:
            self.status("thinking", f"Verified {move} · Stockfish thinking")
        else:
            self.status("ready", f"Verified {move} · Your move")

    def turn(self, action):
        if action == "rescan" and self.phase == "blocked":
            # No transfer started. Retry localization for the same engine move.
            move, self.pending = self.pending, None
            self.phase = "thinking"
            self.execute(move)
        elif action == "rescan" and self.phase == "paused":
            mujoco.mj_step(self.arm.model, self.arm.data, 50)
            self.verify()
        elif self.phase == "ready":
            move = self.board.parse_uci(action)
            if not move or move.promotion not in (None, chess.QUEEN):
                raise ValueError("Select a legal move. Only queen promotion is supported.")
            self.execute(move)
        else:
            raise ValueError("Wait for verification")
        if self.phase == "thinking":
            reply = self.engine.play(self.board, chess.engine.Limit(depth=8)).move
            self.execute(reply)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stockfish", default=shutil.which("stockfish"))
    parser.add_argument("--demo", type=int, metavar="ROUNDS", help="Play both sides for a headless test")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not args.stockfish or (args.demo is not None and args.demo < 1):
        parser.error("Provide Stockfish and a positive demo length")
    models = load()
    with chess.engine.SimpleEngine.popen_uci(args.stockfish) as engine:
        if args.demo is None:
            from .play_ui import serve
            serve(Game, engine, models, args.port)
            return
        game = Game(engine, models)
        try:
            for _ in range(args.demo):
                game.turn(engine.play(game.board, chess.engine.Limit(depth=6)).move.uci())
                if game.phase in ("paused", "blocked"):
                    raise SystemExit(game.message)
                if game.phase == "over":
                    break
            print(game.board.fen())
        finally:
            game.close()


if __name__ == "__main__":
    main()
