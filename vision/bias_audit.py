"""Training counts, displacement and rotation by class and square."""
from collections import Counter
import csv,json
from pathlib import Path
import chess
import numpy as np
from .generate_dataset import square_xy
from .displaced_data import BINS

OUT=Path("results/bias")
ROOT=Path("vision/data/bias")
CL=".PNBRQKpnbrqk"


def audit(name,manifest,split):
    counts=np.zeros((13,64,10),dtype=int)
    for row in map(json.loads,open(manifest)):
        if row["split"]!=split:
            continue
        for i,s in enumerate(chess.SQUARE_NAMES):
            p=row["pieces"].get(s)
            c=CL.index(p["symbol"]) if p else 0
            counts[c,i,0]+=1
            if p:
                r=np.linalg.norm(np.array(p["xyz"][:2])-square_xy(i))*1000
                assert r<12.000001
                counts[c,i,1+np.searchsorted(BINS[1:-1],r,side="right")]+=1
                counts[c,i,6+int(np.degrees(p["yaw_offset_rad"])%360//90)]+=1
    with (OUT/f"{name}_distribution.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(["class","square","count","0-2","2-5","5-8","8-10","10-12","0-90","90-180","180-270","270-360"])
        for c,label in enumerate(CL):
            for i,s in enumerate(chess.SQUARE_NAMES):
                w.writerow([label,s,*counts[c,i]])
            w.writerow([label,"all",*counts[c].sum(0)])
    print(name,counts[:,:,0].sum(1),np.sum(counts[1:,:,0]==0),np.sum(counts[1:,:,0]<5))


if __name__=="__main__":
    for name in ("boards","displaced"):
        audit(name,Path("vision/data")/name/"labels.jsonl","train")
    if (ROOT/"labels.jsonl").exists():
        for name in ("balanced","control","synthetic","val","legal"):
            audit(name,ROOT/"labels.jsonl",name)
