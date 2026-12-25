"""Shared between record.py and policy_eval.py: what the policy sees and outputs.

Units match LeRobot's so101_follower defaults: joints in degrees, gripper 0-100.
The extra numbers in observation.environment_state are the pick and place
points, because ACT does not read the task text and would not know which piece to move.
"""
import mujoco
import numpy as np

FPS = 30
H, W = 240, 320
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMERAS = {"overhead": "overhead", "wrist": "wrist_cam"}   # dataset name: MuJoCo name
JAW_MIN, JAW_MAX = -0.1745, 1.7453

motor = {"dtype": "float32", "shape": (6,), "names": [f"{j}.pos" for j in JOINTS]}
FEATURES = {
    "observation.state": motor,
    "action": motor,
    "observation.environment_state": {"dtype": "float32", "shape": (4,),
                                      "names": ["pick_x", "pick_y", "place_x", "place_y"]},
    **{f"observation.images.{c}": {"dtype": "video", "shape": (H, W, 3),
                                   "names": ["height", "width", "channels"]} for c in CAMERAS},
}


def to_lerobot(q):
    jaw = (q[5] - JAW_MIN) / (JAW_MAX - JAW_MIN) * 100
    return np.r_[np.degrees(q[:5]), np.clip(jaw, 0, 100)].astype(np.float32)


def from_lerobot(a):
    return np.r_[np.radians(a[:5]), JAW_MIN + a[5] / 100 * (JAW_MAX - JAW_MIN)]


def observe(renderer, data, pick_xy, place_xy):
    out = {"observation.state": to_lerobot(data.qpos[:6]),
           "observation.environment_state": np.r_[pick_xy, place_xy].astype(np.float32)}
    for name, camera in CAMERAS.items():
        renderer.update_scene(data, camera)
        out[f"observation.images.{name}"] = renderer.render().copy()
    return out


def jitter(model, data, rng, mm=2.5):
    """Nudge every piece, and the light, so no two episodes look the same."""
    data.qpos[6:].reshape(-1, 7)[:, :2] += rng.uniform(-mm, mm, ((model.nq - 6) // 7, 2)) / 1000
    model.vis.headlight.diffuse[:] = rng.uniform(0.1, 0.4)
    model.vis.headlight.ambient[:] = rng.uniform(0.1, 0.4)
    mujoco.mj_step(model, data, 200)
