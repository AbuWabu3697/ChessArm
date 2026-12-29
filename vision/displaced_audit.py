"""Check data partitioning, physical clearances and sampling after rendering."""
from collections import Counter
import json
from pathlib import Path

import chess
import numpy as np

from .displaced_data import BINS, RADII, ROOT, square_xy
from .camera import SIM


def audit():
    for path in (SIM/"pieces").glob("*.stl"):
        data = np.fromfile(path, offset=84, dtype="3f4,(3,3)f4,u2")
        verts = data["f1"].reshape(-1,3)
        kind = "king" if path.stem=="finial" else path.stem
        assert np.linalg.norm(verts[:,:2],axis=1).max() <= RADII[chess.piece_symbol(chess.PIECE_NAMES.index(kind))]
    old = list(map(json.loads, open("vision/data/boards/labels.jsonl")))
    rows = list(map(json.loads,open(ROOT/"labels.jsonl")))
    assert len(set(r["seed"] for r in rows))==len(rows)
    old_positions = {r["fen"].split()[0] for r in old}
    old_seeds = {r["seed"] for r in old}
    base = [np.linalg.norm(square_xy(chess.parse_square(s))-p["xyz"][:2])*1000
            for r in old if r["split"]=="train" for s,p in r["pieces"].items()]
    result = dict(original_max_mm=max(base))
    for split in ("train","val","test"):
        subset = [r for r in rows if r["split"]==split]
        bands, directions, yaw, colors, positions = (Counter() for _ in range(5))
        gap = np.inf
        for r in subset:
            if split=="test":
                assert r["seed"] not in old_seeds and r["fen"].split()[0] not in old_positions
            xy, radii = [], []
            for name,p in r["pieces"].items():
                i = chess.parse_square(name)
                right,up = r["offset_mm"][name]
                center = np.array(p["xyz"][:2])*1000
                assert np.allclose(center-square_xy(i)*1000,[up,-right])
                xy.append(center)
                radii.append(RADII[p["symbol"].lower()])
                dist = np.hypot(right,up)
                assert 0 <= dist < 12
                bands[int(np.searchsorted(BINS,dist,side="right")-1)] += 1
                directions[int((np.degrees(np.arctan2(up,right))+22.5)%360//45)] += 1
                yaw[int(np.degrees(p["yaw_offset_rad"])%360//90)] += 1
                colors[("dark","light")[(i%8+i//8)%2]] += 1
                positions[("center","edge","corner")[int(i%8 in (0,7))+int(i//8 in (0,7))]] += 1
            delta = np.array(xy)[:,None,:]-np.array(xy)
            gaps = np.linalg.norm(delta,axis=2)-np.add.outer(radii,radii)
            np.fill_diagonal(gaps,np.inf)
            gap = min(gap,gaps.min())
        assert gap >= 0 and len(directions)==8 and len(yaw)==4
        counts = [bands[i] for i in range(5)]
        assert np.max(abs(np.array(counts)-sum(counts)*np.array([.2,.25,.25,.15,.15]))) <= 1
        result[split] = dict(counts=counts,min_clearance_mm=gap,directions=directions,
            yaw=yaw,colors=colors,positions=positions,sparse=sum(len(r["pieces"])<=16 for r in subset),
            crowded=sum(len(r["pieces"])>=28 for r in subset))
    return result


if __name__ == "__main__":
    print(json.dumps(audit(),indent=2))
