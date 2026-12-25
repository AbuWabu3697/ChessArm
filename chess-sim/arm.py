"""Scripted pick and place for the SO-101: inverse kinematics plus waypoints."""
import copy

import mujoco
import numpy as np
from scipy.optimize import least_squares

from scene import BOARD_TOP

FIXED_JAW_X = -0.0075   # inner face of the fixed jaw, in the gripper frame
TIP_Z = -0.097          # height of the gripping point, in the gripper frame
JAW_CLEARANCE = 0.004   # gap between the fixed jaw and the piece before closing
OPEN, CLOSED = 0.06, -0.17   # gripper joint angles (radians); 0.06 is a 20 mm gap
TALLEST = 0.064 + 0.006      # carry pieces this far above the board (king + margin)
GRIP_AT = 0.72               # grip this far up the piece (fraction of its height)
MARGIN = 0.002               # keep the arm this far from everything it is not holding
HOME = np.array([1.5, -1.4, 1.2, 1.0, 0.0])   # folded, turned away so the overhead camera sees the board


class Arm:
    def __init__(self, model, data, on_step=None):
        self.m, self.d = model, data
        self.scratch = mujoco.MjData(model)          # IK never touches the live state
        self.gripper = model.body("gripper").id
        self.lo, self.hi = model.jnt_range[:5].T
        self.on_step = on_step
        self.jaw = OPEN
        arm_bodies = {i for i in range(model.nbody) if model.body_rootid[i] == model.body("base").id}
        self.arm_geoms = np.array([model.geom_bodyid[g] in arm_bodies for g in range(model.ngeom)])
        self.planning = copy.deepcopy(model)         # same scene, arm "fattened" by MARGIN
        self.planning.geom_margin[self.arm_geoms] = MARGIN

    # ---- kinematics -------------------------------------------------------
    def _pose(self, q, offset):
        self.scratch.qpos[:5] = q
        mujoco.mj_kinematics(self.m, self.scratch)
        rot = self.scratch.xmat[self.gripper].reshape(3, 3)
        return self.scratch.xpos[self.gripper] + rot @ offset, rot

    def ik(self, target, tilt, roll, offset, seed, hold_lean=1.0):
        """Joint angles that put `offset` (gripper frame) on `target` (world frame).

        hold_lean: below 1 the lean may drift, so the arm can reach further.

        Returns (angles, miss in metres). A miss of 1.0 means the lean is not possible there.

        tilt: how far the gripper leans outward from straight down.
        roll: wrist angle, which sets the direction the jaws close in.
        """
        out = target[:2] - [0.0388, 0]               # horizontal direction, shoulder to target
        pan = -np.arctan2(out[1], out[0])
        out = out / np.linalg.norm(out)

        def error(q):
            pos, rot = self._pose(q, offset)
            down = -rot[:, 2]
            lean = np.arctan2(down[:2] @ out, -down[2])
            return np.r_[(pos - target) * 100, (lean - tilt) * hold_lean, q[4] - roll]

        start = np.clip(np.r_[pan, seed[1:]], self.lo + 1e-3, self.hi - 1e-3)
        sol = least_squares(error, start, bounds=(self.lo, self.hi), xtol=1e-8)
        e = error(sol.x)
        miss = np.linalg.norm(e[:3]) / 100
        return sol.x, (miss if hold_lean < 1 or abs(e[3]) < np.radians(1.5) else 1.0)

    def _overlap(self, q, jaw, ignore):
        """How far (m) the arm intrudes on the MARGIN around other things, or on itself."""
        self.scratch.qpos[:] = self.d.qpos
        self.scratch.qpos[:5], self.scratch.qpos[5] = q, jaw
        mujoco.mj_kinematics(self.planning, self.scratch)
        mujoco.mj_comPos(self.planning, self.scratch)
        mujoco.mj_collision(self.planning, self.scratch)
        worst = 0.0
        for c in self.scratch.contact[: self.scratch.ncon]:
            a, b = c.geom
            on_arm = int(self.arm_geoms[a]) + int(self.arm_geoms[b])
            if on_arm == 0 or ignore in (self.m.geom_bodyid[a], self.m.geom_bodyid[b]):
                continue
            worst = max(worst, -c.dist if on_arm == 2 else MARGIN - c.dist)
        return worst

    def lift_path(self, xy, z_low, z_high, offset, low, tilt, roll, steps=9):
        """Joint waypoints straight up from z_low to z_high, or None if impossible.

        Lets the lean drift smoothly where the arm would otherwise run out of reach.
        """
        path = [low]
        for z in np.linspace(z_low, z_high, steps)[1:]:
            q, miss = self.ik(np.r_[xy, z], tilt, roll, offset, path[-1], hold_lean=0.05)
            if miss > 0.003:
                return None
            path.append(q)
        return path

    def plan(self, src, dst, z, z_high, pick_off, hold_off, body):
        """Waypoints for the pick and the place, using one lean and wrist roll for both.

        A piece keeps its angle to the gripper once it is held, so it only lands
        upright if the gripper leans the same way at the pick and at the place.
        Side-on rolls (90) come first: the jaws then stay parallel to a piece
        however far the gripper leans.
        """
        best = None
        for tilt in np.radians(range(0, 66, 5)):
            for roll in np.radians([90, -90, 80, -80, 100, -100, 70, -70, 110, -110, 60, -60]):
                paths = []
                for xy, height, offset in ((src, z, pick_off), (dst, z + 0.001, hold_off)):
                    low, miss = self.ik(np.r_[xy, height], tilt, roll, offset, [0, 0.0, 0.3, 1.0, roll])
                    path = self.lift_path(xy, height, z_high, offset, low, tilt, roll) if miss < 0.002 else None
                    if path is None:
                        break
                    paths.append(path)
                if len(paths) < 2:
                    continue
                hit = max(self._overlap(q, OPEN, body) for path in paths for q in path)
                if best is None or hit < best[0] - 2e-4:
                    best = (hit, *paths)
                if hit == 0:
                    return best
        if best is None:
            raise RuntimeError(f"no single lean reaches both {np.round(src, 3)} and {np.round(dst, 3)}")
        return best

    # ---- motion -----------------------------------------------------------
    def move(self, q, seconds, jaw=None):
        """Smoothly move the joint targets, stepping physics as we go."""
        jaw = self.jaw if jaw is None else jaw
        start, goal = self.d.ctrl[:6].copy(), np.r_[q, jaw]
        n = int(seconds / self.m.opt.timestep)
        for i in range(n):
            s = (i + 1) / n
            self.d.ctrl[:6] = start + (goal - start) * s * s * (3 - 2 * s)
            mujoco.mj_step(self.m, self.d)
            if self.on_step:
                self.on_step()
        self.jaw = jaw

    def home(self):
        self.move(HOME, 1.0, OPEN)

    def reset(self):
        """Start the simulation at the home pose and let the pieces settle."""
        self.d.qpos[:6] = self.d.ctrl[:6] = np.r_[HOME, OPEN]
        mujoco.mj_step(self.m, self.d, 300)

    def pick_and_place(self, body_name, dest_xy, height, shaft_d, *, source_xy=None):
        """Move one piece. Returns distance (m) from the target, and its lean (deg)."""
        body = self.m.body(body_name).id
        grip_h = height * GRIP_AT
        z = BOARD_TOP + grip_h
        radius = shaft_d / 2
        pick_off = np.array([FIXED_JAW_X + JAW_CLEARANCE + radius, 0, TIP_Z])
        hold_off = np.array([FIXED_JAW_X + radius, 0, TIP_Z])

        # Legacy scripted runs can use the simulator. Camera mode supplies both targets.
        src = self.d.xpos[body][:2].copy() if source_xy is None else source_xy
        z_high = z + TALLEST
        self.overlap, pick, place = self.plan(src, dest_xy, z, z_high, pick_off, hold_off, body)

        self.move(pick[-1], 1.2, OPEN)
        for q in pick[-2::-1]:
            self.move(q, 0.12)
        self.move(pick[0], 0.2)
        self.move(pick[0], 0.5, CLOSED)
        for q in pick[1:]:
            self.move(q, 0.12)

        self.move(place[-1], 1.2)
        for q in place[-2::-1]:
            self.move(q, 0.15)
        self.move(place[0], 0.3)
        self.move(place[0], 0.4, OPEN)
        for q in place[1:]:
            self.move(q, 0.12)

        self.move(place[-1], 0.2)
        miss = np.linalg.norm(self.d.xpos[body][:2] - dest_xy)
        lean = np.degrees(np.arccos(np.clip(self.d.xmat[body][8], -1, 1)))
        return miss, lean
