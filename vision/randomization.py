"""All distances in metres, camera angles in degrees and colours in [0,1]."""
import numpy as np
from scipy.ndimage import gaussian_filter

PALETTES = {
    "maple": ([.86,.75,.58],[.46,.29,.17]),
    "sage": ([.86,.88,.75],[.33,.48,.36]),
    "slate": ([.85,.84,.80],[.35,.39,.46]),
    "walnut": ([.89,.71,.48],[.37,.21,.13]),
}


def sample(rng):
    azimuth = rng.uniform(0, 2*np.pi)
    elevation = rng.uniform(.85, 1.42)
    return dict(
        palette=str(rng.choice(list(PALETTES))),
        camera_offset=rng.uniform([-.010,-.010,-.035],[.010,.010,.035]).tolist(),
        rotation=rng.uniform([-2,-2,-8],[2,2,8]).tolist(),
        fovy=float(rng.uniform(42,46)),
        light=[float(np.cos(azimuth)*np.cos(elevation)),float(np.sin(azimuth)*np.cos(elevation)),
               float(np.sin(elevation))],
        exposure=float(rng.uniform(.78,1.13)),
        white_balance=rng.uniform(.94,1.06,3).tolist(),
        white=rng.uniform([.81,.76,.64],[.97,.95,.9]).tolist(),
        black=rng.uniform([.095,.09,.08],[.24,.23,.26]).tolist(),
        noise=float(rng.uniform(0,4)), blur=float(rng.uniform(0,.75)),
        grain=float(rng.uniform(.01,.07)),
    )


def finish(rgb, style, rng):
    pixels = rgb.astype(np.float32)
    if style["blur"] > .25:
        pixels = gaussian_filter(pixels, style["blur"], axes=(0,1))
    pixels *= np.array(style["white_balance"]) * style["exposure"]
    pixels += rng.standard_normal(pixels.shape,dtype=np.float32)*style["noise"]
    return pixels.clip(0,255).astype(np.uint8)
