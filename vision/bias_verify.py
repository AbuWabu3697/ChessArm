"""Validate each generated configuration, excluding historical replays."""
from collections import Counter
import json
import chess
import numpy as np
from PIL import Image
from .bias_audit import ROOT,OUT,CL,audit
from .displaced_data import RADII,square_xy
from .bias_data import SEEDS


def verify():
    seen=set()
    seeds={}
    for d in ("boards","displaced"):
        for r in map(json.loads,open(ROOT.parent/d/"labels.jsonl")):
            seen.add(r["fen"].split()[0])
            seeds[r["seed"]]="historical"
    counts=Counter()
    coverage=Counter()
    minimum=100.
    styles={}
    probes={}
    partitions=Counter()
    for r in map(json.loads,open(ROOT/"labels.jsonl")):
        key=r["split"]
        group="train" if key in ("balanced","control") else key
        assert seeds.setdefault(r["seed"],group)==group
        b=chess.Board(r["fen"])
        assert b.board_fen() not in seen
        seen.add(b.board_fen())
        if key=="legal":
            legal=chess.Board()
            for move in r["moves"]:
                legal.push_uci(move)
            assert b.fen()==legal.fen()
        with Image.open(ROOT/r["image"]) as im:
            assert im.size==(448,448) and im.mode=="RGB"
            im.verify()
        if group=="train":
            pair=(r["style"],sorted(r["pieces"]))
            assert styles.setdefault(r["seed"],pair)==pair
        counts[key]+=1
        partitions[key]+=len(r["pieces"])
        centers,radii=[],[]
        for i,s in enumerate(chess.SQUARE_NAMES):
            p=b.piece_at(i)
            assert r["labels"][s]==(p.symbol() if p else ".")
            if not p:
                continue
            obj=r["pieces"][s]
            assert obj["symbol"]==p.symbol() and obj["pixels"]>0
            center=np.array(obj["xyz"][:2])*1000
            dx,dy=r["offset_mm"][s]
            assert np.allclose(center-square_xy(i)*1000,[dy,-dx])
            assert np.hypot(dx,dy)<=12
            centers.append(center)
            radii.append(RADII[p.symbol().lower()])
            coverage[key,p.symbol(),s]+=1
            if key=="probe":
                config=(dx,dy,obj["yaw_offset_rad"],r["style"])
                assert probes.setdefault(p.symbol(),config)==config
        if len(centers)>1:
            gap=np.linalg.norm(np.array(centers)[:,None]-centers,axis=2)-np.add.outer(radii,radii)
            np.fill_diagonal(gap,np.inf)
            minimum=min(minimum,gap.min())
            assert minimum>=0
    assert counts==dict(val=320,balanced=3200,control=3200,synthetic=320,legal=120,probe=768)
    for key,n in dict(balanced=100,val=10,synthetic=10,probe=1).items():
        assert all(coverage[key,c,s]==n for c in CL[1:] for s in chess.SQUARE_NAMES)
    assert partitions["control"]==76800
    print(json.dumps(dict(boards=counts,occupied=partitions,minimum_clearance_mm=minimum),indent=2))


if __name__=="__main__":
    verify()
