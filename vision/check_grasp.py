"""Controlled MuJoCo perturbations. Ground truth is for scoring only."""
import json

import mujoco
import numpy as np

from .autonomous import Game, load


def displace(arm, square, offset_mm):
    name = arm.at[square]
    joint = arm.model.body(name).jntadr[0]
    addr = arm.model.jnt_qposadr[joint]
    arm.data.qpos[addr:addr+2] += np.asarray(offset_mm) * .001
    mujoco.mj_step(arm.model, arm.data, 80)


def check():
    models = load()
    rows = []
    for uci, offset in [("e7e5", (4, -3)), ("b8c6", (-4, 3)), ("c7c5", (0, 6)),
                        ("g8f6", (3, -4)), ("d7d5", (-5, 0))]:
        game = Game(None, models)
        try:
            game.execute(game.board.parse_uci("e2e4"))
            if game.phase != "thinking":
                raise RuntimeError(game.message)
            src = uci[:2]
            displace(game.arm, src, offset)
            body = game.arm.at[src]
            actual = game.arm.data.body(body).xpos[:2].copy()
            game.execute(game.board.parse_uci(uci))
            if not game.last_targets:
                raise RuntimeError(game.message)
            xy, _, fit = game.last_targets[0]
            error = np.linalg.norm(xy - actual)*1000
            rows.append(dict(move=uci, offset_mm=offset, error_mm=round(float(error), 3),
                             fit=round(fit, 3), verified=game.phase == "ready",
                             message=game.message))
        finally:
            game.close()
    print(json.dumps(rows, indent=2))
    if not all(r["verified"] and r["error_mm"] < 1 for r in rows):
        raise SystemExit("At least one grasp or visual check failed")


if __name__ == "__main__":
    check()
