"""Camera eyes: read the board from the overhead camera image, not from the simulator's state.

The method would work on a real camera too:
  1. Calibrate once: take a picture of the empty board.
  2. For each square, look at a small patch around its centre.
     Many pixels changed from the empty picture -> a piece is there.
  3. Many of the changed pixels are bright -> white piece, dark -> black piece.
"""
import chess
import mujoco
import numpy as np

from checkmate.contracts import Reading
from scene import BOARD_TOP, SQUARE, square_xy

W, H = 640, 480
PATCH = 0.30 * SQUARE     # half-width (m) of the patch looked at in each square
# Tuned on 30 random positions with the carved mesh pieces: empty squares change 0% of their
# patch, pieces 44% or more. Of the changed pixels, 46%+ are brighter than 120 for a white piece,
# 21% or fewer for a black one. (A plain average fails: a tall white king's shadow and its dark
# carving darken its own square.)
CHANGED = 10              # pixel difference (0-255, mean over RGB) that counts as "changed"
OCCUPIED = 0.20           # fraction of changed pixels that means a piece is there
BRIGHT, WHITE = 120, 0.33 # a white piece: more than WHITE of the changed pixels are above BRIGHT


class CameraEyes:
    def __init__(self, model, data, camera="overhead"):
        self.m, self.d, self.camera = model, data, camera
        self.renderer = mujoco.Renderer(model, H, W)
        self.patches = {sq: self._patch(sq) for sq in chess.SQUARE_NAMES}
        self.empty = self._empty_board()
        self.last_image = None

    # ---- geometry -----------------------------------------------------------
    def _project(self, p):
        """World point -> (column, row) pixel in the camera image."""
        cam = self.m.camera(self.camera).id
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)
        pos, rot = self.d.cam_xpos[cam], self.d.cam_xmat[cam].reshape(3, 3)
        x, y, z = rot.T @ (p - pos)                      # camera looks down its -z axis
        f = (H / 2) / np.tan(np.radians(self.m.cam_fovy[cam]) / 2)
        return W / 2 + f * x / -z, H / 2 - f * y / -z

    def _patch(self, sq):
        centre = square_xy(chess.parse_square(sq))
        corners = [self._project(np.r_[centre + [dx, dy], BOARD_TOP])
                   for dx in (-PATCH, PATCH) for dy in (-PATCH, PATCH)]
        cols, rows = zip(*corners)
        return (slice(int(min(rows)), int(max(rows)) + 1), slice(int(min(cols)), int(max(cols)) + 1))

    # ---- images -------------------------------------------------------------
    def snapshot(self, data=None):
        self.renderer.update_scene(data or self.d, self.camera)
        return self.renderer.render().copy()

    def _empty_board(self):
        """The calibration picture: every piece moved far away."""
        scratch = mujoco.MjData(self.m)
        scratch.qpos[:] = self.d.qpos
        for j in range(self.m.njnt):
            if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                scratch.qpos[self.m.jnt_qposadr[j] + 2] = -10.0
        mujoco.mj_forward(self.m, scratch)
        return self.snapshot(scratch).astype(int)

    def read(self) -> Reading:
        image = self.snapshot()
        self.last_image = image
        out: Reading = {}
        for sq, (rows, cols) in self.patches.items():
            now = image[rows, cols].astype(int)
            changed = np.abs(now - self.empty[rows, cols]).mean(axis=2) > CHANGED
            if changed.mean() < OCCUPIED:
                out[sq] = "."
            else:
                out[sq] = "w" if (now[changed].mean(axis=1) > BRIGHT).mean() > WHITE else "b"
        return out


def show(reading: Reading) -> str:
    """What the camera saw, as text, White at the bottom."""
    rows = []
    for rank in "87654321":
        rows.append(rank + "  " + " ".join(reading[f + rank] for f in "abcdefgh"))
    rows.append("   a b c d e f g h")
    return "\n".join(rows)
