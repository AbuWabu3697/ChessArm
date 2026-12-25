"""Success rate of a trained policy by move type, in simulation.

python policy_eval.py outputs/train/act_chess/checkpoints/last/pretrained_model --trials 25
"""
import argparse
from collections import defaultdict

import chess
import mujoco
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from checkmate.plan import plan
from evaluate import sample
from lerobot_io import FPS, H, W, from_lerobot, jitter, observe
from scene import place_xy
from sim_arm import SimArm

ap = argparse.ArgumentParser()
ap.add_argument("policy")
ap.add_argument("--trials", type=int, default=25, help="per move type")
ap.add_argument("--seconds", type=float, default=12.0, help="time limit per pick and place")
ap.add_argument("--device", default="cuda")
a = ap.parse_args()

config = PreTrainedConfig.from_pretrained(a.policy)
config.device = a.device
policy = get_policy_class(config.type).from_pretrained(a.policy, config=config)
before, after = make_pre_post_processors(
    config, a.policy, preprocessor_overrides={"device_processor": {"device": a.device}})
rng = np.random.default_rng(1000)
score = defaultdict(list)

for kind, fen, uci in sample(a.trials, seed=1000):    # seed not used in training
    board, move = chess.Board(fen), chess.Move.from_uci(uci)
    sim = SimArm(board)
    sim.connect()
    jitter(sim.model, sim.data, rng)
    renderer = mujoco.Renderer(sim.model, H, W)
    for step in plan(board, move):
        name, goal = sim.at.pop(step.pick), place_xy(step.place)
        pick = sim.data.body(name).xpos[:2].copy()
        policy.reset()
        for _ in range(int(a.seconds * FPS)):
            obs = observe(renderer, sim.data, pick, goal)
            batch = {k: torch.from_numpy(v) for k, v in obs.items()}
            for k in batch:
                if "images" in k:
                    batch[k] = batch[k].permute(2, 0, 1).float() / 255
            batch["task"] = f"move the piece on {step.pick} to {step.place}"
            with torch.inference_mode():
                action = after(policy.select_action(before(batch)))
            sim.data.ctrl[:6] = from_lerobot(action.squeeze(0).cpu().numpy())
            mujoco.mj_step(sim.model, sim.data, round(1 / FPS / sim.model.opt.timestep))
        sim.at[step.place], sim.home_xy[name] = name, goal
    renderer.close()
    score[kind].append(not sim.disturbed())
    print(f"{'ok  ' if score[kind][-1] else 'FAIL'} {kind} {uci}", flush=True)

for kind, wins in score.items():
    print(f"{kind:9} {sum(wins)}/{len(wins)}")
