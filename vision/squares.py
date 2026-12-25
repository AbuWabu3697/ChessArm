"""Training crops from supplied corners. Live play must estimate the corners."""
import cv2
import numpy as np


def transform(corners, side=32):
    """Map the four outside corners (a8, h8, h1, a1) to a square image."""
    edge = 8*side
    target = np.float32([[0,0],[edge,0],[edge,edge],[0,edge]])-.5
    return cv2.getPerspectiveTransform(np.float32(corners), target)


def crops(rgb, corners, side=32):
    """Return RGB crops in python-chess order a1, b1, ..., h8."""
    warped = cv2.warpPerspective(rgb, transform(corners,side), (8*side,8*side))
    grid = warped.reshape(8,side,8,side,3).transpose(0,2,1,3,4)
    return grid[::-1].reshape(64,side,side,3)
