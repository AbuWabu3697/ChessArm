"""Record scripted demonstrations as a LeRobot dataset. One episode = one pick and place.

python record.py --repo-id YOU/checkmate-sim --episodes 200 --root data/checkmate-sim
"""
import argparse
from pathlib import Path

import chess
import mujoco
import numpy as np
from lerobot.datasets import LeRobotDataset

from checkmate.plan import plan
from evaluate import sample
from lerobot_io import FEATURES, FPS, H, W, jitter, observe, to_lerobot
from scene import place_xy
from sim_arm import SimArm

ap = argparse.ArgumentParser()
ap.add_argument("--repo-id", default="local/checkmate-sim")
ap.add_argument("--root", type=Path, default=Path("data/checkmate-sim"))
ap.add_argument("--episodes", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--push", action="store_true", help="upload to the Hugging Face Hub")
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
dataset = LeRobotDataset.create(a.repo_id, FPS, FEATURES, root=a.root, robot_type="so101_follower")
cases = sample(a.episodes // 4 + 1, a.seed)
rng.shuffle(cases)
saved = dropped = 0

for kind, fen, uci in cases:
    board, move = chess.Board(fen), chess.Move.from_uci(uci)
    sim = SimArm(board)
    sim.connect()
    jitter(sim.model, sim.data, rng)
    renderer = mujoco.Renderer(sim.model, H, W)
    for step in plan(board, move):
        if saved == a.episodes:
            break
        goal = place_xy(step.place)
        pick = sim.data.body(sim.at[step.pick]).xpos[:2].copy()
        task = f"move the piece on {step.pick} to {step.place}"
        next_frame = [sim.data.time]

        def on_step():
            if sim.data.time >= next_frame[0]:
                next_frame[0] += 1 / FPS
                frame = observe(renderer, sim.data, pick, goal)
                dataset.add_frame({**frame, "action": to_lerobot(sim.data.ctrl[:6]), "task": task})

        sim.arm.on_step = on_step
        ok = sim.do(step).ok and not sim.disturbed()
        sim.arm.on_step = None
        if not ok:                       # never teach the policy from a failure
            dataset.clear_episode_buffer()
            dropped += 1
            break
        dataset.save_episode()
        saved += 1
        print(f"{saved}/{a.episodes} {kind}: {task}", flush=True)
    renderer.close()

dataset.finalize()
print(f"saved {saved} episodes, dropped {dropped}, in {a.root}")
if a.push:
    dataset.push_to_hub()
