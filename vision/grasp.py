"""RGB grasp targeting for the fixed, downward-looking MuJoCo overhead camera."""
from functools import lru_cache

import chess
import cv2
import numpy as np
import trimesh

from .camera import SIM
from .localize import BoardUncertain, corners, refine
from .squares import transform

# Independent mount calibration in robot-base metres. No live body poses.
OPTICAL_XY = np.array([.264, 0.])
DEPTH = .550 - .010
SIDE = 448
FOCAL = SIDE / (2 * np.tan(np.deg2rad(45 / 2)))
CENTER = (SIDE - 1) / 2
EXPECTED_QUAD = CENTER + (.031 * 4 * FOCAL / DEPTH) * np.array(
    [[-1, -1], [1, -1], [1, 1], [-1, 1]])


def robot_xy(pixel):
    return OPTICAL_XY - (np.asarray(pixel)[::-1] - CENTER) * DEPTH / FOCAL


def pixel_xy(xy):
    return CENTER - (np.asarray(xy) - OPTICAL_XY)[::-1] * FOCAL / DEPTH


def square_pixel(quad, name):
    sq = chess.parse_square(name)
    point = np.float32([[[chess.square_file(sq), 7-chess.square_rank(sq)]]])
    point = (point + .5) * 32 - .5
    return cv2.perspectiveTransform(point, np.linalg.inv(transform(quad)))[0, 0]


@lru_cache(maxsize=12)
def mesh(symbol):
    name = chess.piece_name(chess.Piece.from_symbol(symbol).piece_type)
    obj = trimesh.load_mesh(SIM / "pieces" / (name + ".stl"))
    vertices = np.asarray(obj.vertices) * .001
    if symbol.islower():
        vertices[:, :2] *= -1
    return vertices, obj.faces


def silhouette(symbol, center):
    # Perspective shifts the top of a tall piece away from its base.
    # Project the design mesh at the nominal location to account for this.
    vertices, faces = mesh(symbol)
    rays = (robot_xy(center) - OPTICAL_XY + vertices[:, :2])[:, ::-1]
    uv = CENTER - rays * FOCAL / (DEPTH - vertices[:, 2:])
    origin = np.floor(uv.min(0)).astype(int) - 1
    size = np.ceil(uv.max(0)).astype(int) - origin + 2
    mask = np.zeros(tuple(size[::-1] * 4), np.uint8)
    pixels = np.int32(np.round(4 * (uv - origin) + 1.5))
    for triangle in pixels[faces]:
        cv2.fillConvexPoly(mask, triangle, 255)
    return cv2.resize(mask, tuple(size), interpolation=cv2.INTER_AREA), origin


def locate_piece(rgb, center, symbol):
    template, origin = silhouette(symbol, center)
    pad = 10
    x, y = origin - pad
    h, w = template.shape
    crop = rgb[y:y+h+2*pad, x:x+w+2*pad]
    if crop.shape[:2] != (h+2*pad, w+2*pad):
        raise BoardUncertain("Pickup outside calibrated image")
    # Ratios are specific to the simulated materials and invariant to shading.
    r, g, b = crop.astype(np.float32).transpose(2, 0, 1)
    if symbol.isupper():
        mask = (g > .90*r) & (b < .88*r) & (b > .73*r)
    else:
        mask = (b > 1.17*r) & (g < b) & (b > 10)
    scores = cv2.matchTemplate(mask.astype(np.uint8)*255, template, cv2.TM_CCORR_NORMED)
    _, score, _, (i, j) = cv2.minMaxLoc(scores)
    if score < .80 or max(abs(i-pad), abs(j-pad)) >= pad:
        raise BoardUncertain(f"Unreliable {symbol} silhouette ({score:.2f})")

    def peak(a, b, c):
        return .5 * (a-c) / min(a-2*b+c, -1e-6)

    shift = np.array([i + peak(*scores[j, i-1:i+2]),
                      j + peak(*scores[j-1:j+2, i])]) - pad
    # Reject shifts beyond the controller's placement tolerance.
    offset = robot_xy(center + shift) - robot_xy(center)
    if np.linalg.norm(offset) > .008:
        raise BoardUncertain("Piece too far from square center")
    return robot_xy(center + shift), score


def targets(detector, rgb, steps, fixture_xy):
    """Preflight every transfer from a single parked-arm image."""
    if rgb.shape != (SIDE, SIDE, 3):
        raise BoardUncertain("Unexpected camera resolution")
    quad, _ = refine(rgb, corners(detector, rgb))
    if np.max(np.linalg.norm(quad - EXPECTED_QUAD, axis=1)) > 4:
        raise BoardUncertain("Check overhead camera calibration")
    planned = []
    for step in steps:
        center = (pixel_xy(fixture_xy(step.pick)) if step.pick.startswith("spare:")
                  else square_pixel(quad, step.pick))
        source, score = locate_piece(rgb, center, step.piece)
        goal = (fixture_xy(step.place) if step.place.startswith("grave:")
                else robot_xy(square_pixel(quad, step.place)))
        planned.append((source, goal, score))
    return planned
