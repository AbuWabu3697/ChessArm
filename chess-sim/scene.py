"""Build the MuJoCo scene: SO-101 arm, chess board, 32 pieces, two cameras.

All lengths are in metres. Change SQUARE and PIECES to match your real set.
World frame: the arm's base is at the origin and +x points at the board.
The robot plays White, so a1 is near the arm on its left (+y) side.
"""
from pathlib import Path

import chess
import mujoco
import numpy as np

ARM_XML = Path(__file__).parent / "robotstudio_so101" / "scene.xml"

SQUARE = 0.031        # GUESS: side of one square. Measure your board.
NEAR_EDGE = 0.14      # distance from arm base origin to the near board edge
BOARD_TOP = 0.010     # GUESS: board thickness
GRIP_TORQUE = 0.6     # GUESS: light gripper squeeze. 0.2 drops pieces in this scene.

# type: (total height, base diameter, grip-shaft diameter, mass kg)   GUESSES
PIECES = {
    chess.KING:   (0.064, 0.020, 0.011, 0.012),
    chess.QUEEN:  (0.057, 0.019, 0.011, 0.011),
    chess.BISHOP: (0.047, 0.017, 0.010, 0.008),
    chess.KNIGHT: (0.042, 0.017, 0.010, 0.008),
    chess.ROOK:   (0.038, 0.017, 0.010, 0.008),
    chess.PAWN:   (0.034, 0.015, 0.009, 0.005),
}


def square_xy(square: int) -> np.ndarray:
    """Centre of a square in the world frame."""
    rank, file = chess.square_rank(square), chess.square_file(square)
    return np.array([NEAR_EDGE + (rank + 0.5) * SQUARE, (3.5 - file) * SQUARE])


def tray_xy(slot: int) -> np.ndarray:
    """Off-board spots, level with the board. 0-15 are right of it, 16-31 left."""
    side = -1 if slot < 16 else 1
    row, col = divmod(slot % 16, 8)
    return np.array([NEAR_EDGE + (col + 0.5) * SQUARE, side * (5.0 + row) * SQUARE])


SPARES = {"spare:wq": 18, "spare:bq": 19}      # close to the arm, so any promotion square works
GRAVES = [slot for slot in range(32) if slot not in SPARES.values()]


def place_xy(place: str) -> np.ndarray:
    """"e4", "grave:3" or "spare:wq" -> world xy."""
    if place.startswith("grave:"):
        return tray_xy(GRAVES[int(place[6:])])   # 30 spots, enough for any game
    if place.startswith("spare:"):
        return tray_xy(SPARES[place])
    return square_xy(chess.parse_square(place))


def _add_piece(spec, name, piece, xy):
    height, base_d, shaft_d, mass = PIECES[piece.piece_type]
    rgba = [0.93, 0.87, 0.74, 1] if piece.color else [0.19, 0.21, 0.25, 1]
    body = spec.worldbody.add_body(name=name, pos=[*xy, BOARD_TOP + 0.0005])
    body.add_freejoint()
    base_h = 0.006
    # The carved mesh follows the body. Keep the calibrated grasp and inertia
    # on invisible cylinders, including for the two spare queens.
    facing = [1, 0, 0, 0] if piece.color else [0, 0, 0, 1]
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=chess.piece_name(piece.piece_type),
                  quat=facing, rgba=rgba, group=2, mass=0, contype=0, conaffinity=0)
    if piece.piece_type == chess.KING:
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="finial",
                      rgba=[.86,.54,.16,1], group=2, mass=0, contype=0, conaffinity=0)
    common = dict(group=3, rgba=[0,0,0,0], condim=4, friction=[0.8, 0.005, 0.0001])
    # Base carries most of the mass, like a weighted piece.
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, base_h / 2],
                  size=[base_d / 2, base_h / 2, 0], mass=mass * 0.7, **common)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, (base_h + height) / 2],
                  size=[shaft_d / 2, (height - base_h) / 2, 0], mass=mass * 0.3, **common)


def build(board: chess.Board | None = None):
    """Return (model, data, {place: body name}) for a chess position."""
    board = board or chess.Board()
    spec = mujoco.MjSpec.from_file(str(ARM_XML))
    spec.option.timestep = 0.002
    spec.option.iterations = 50
    spec.option.noslip_iterations = 5   # without this, held pieces creep 1-2 cm
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.headlight.diffuse, spec.visual.headlight.ambient = [0.25] * 3, [0.25] * 3
    for label in [*map(chess.piece_name, chess.PIECE_TYPES), "finial"]:
        path = Path(__file__).resolve().parent / "pieces" / (label + ".stl")
        spec.add_mesh(name=label, file=str(path), scale=[.001]*3)
    world = spec.worldbody

    centre = [NEAR_EDGE + 4 * SQUARE, 0]
    half = 4 * SQUARE + 0.01
    world.add_geom(name="board", type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[*centre, BOARD_TOP / 2], size=[half, half, BOARD_TOP / 2],
                   rgba=[0.35, 0.22, 0.12, 1])
    for side in (-1, 1):  # trays level with the board, for captured and spare pieces
        world.add_geom(name=f"tray{side}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       pos=[centre[0], side * 5.5 * SQUARE, BOARD_TOP / 2],
                       size=[half, SQUARE * 0.95, BOARD_TOP / 2], rgba=[0.3, 0.3, 0.32, 1])
    for sq in chess.SQUARES:
        light = (chess.square_rank(sq) + chess.square_file(sq)) % 2
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, contype=0, conaffinity=0,
                       pos=[*square_xy(sq), BOARD_TOP], size=[SQUARE / 2, SQUARE / 2, 0.0006],
                       rgba=[0.86, 0.75, 0.58, 1] if light else [0.46, 0.29, 0.17, 1])

    # Overhead camera looks straight down. The wrist camera ("wrist_cam") is in the arm model.
    world.add_camera(name="overhead", pos=[*centre, 0.55], quat=[0.7071, 0, 0, -0.7071], fovy=45)
    world.add_camera(name="side", pos=[0.62, -0.42, 0.34],
                     xyaxes=[0.62, 0.78, 0, -0.38, 0.30, 0.87], fovy=45)

    names = {}
    for sq, piece in board.piece_map().items():
        place = chess.square_name(sq)
        names[place] = f"{piece.symbol()}_{place}"
        _add_piece(spec, names[place], piece, square_xy(sq))
    for place in SPARES:
        piece = chess.Piece(chess.QUEEN, place[6] == "w")
        names[place] = f"{piece.symbol()}_spare"
        _add_piece(spec, names[place], piece, place_xy(place))

    model = spec.compile()
    # The servo could crush a chess piece. Cap the gripper at a light squeeze (N m).
    model.actuator("gripper").forcerange[:] = [-GRIP_TORQUE, GRIP_TORQUE]
    return model, mujoco.MjData(model), names
