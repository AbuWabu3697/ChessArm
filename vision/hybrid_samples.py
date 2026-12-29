"""Build immutable paired manifests. Index = 64 * frame ID + square."""
from collections import defaultdict,Counter
import csv,gzip,json,time
import cv2,chess
import numpy as np
from .hybrid_data import ROOT,OUT,DATA,P,rows
from .recognition import CLASSES,tiles
from .displaced_data import BINS


def wait(part):
    for _ in range(900):
        if (ROOT/part/"ready").exists():return
        time.sleep(2)
    raise TimeoutError(part)


def build():
    cv2.setNumThreads(1)
    images=np.lib.format.open_memmap(ROOT/"tiles.npy",mode="w+",dtype="uint8",shape=(6170,64,32,32,3))
    groups=defaultdict(list)
    empty=defaultdict(list)
    meta={}
    val=[]
    def load(root,split,group):
        for r in rows(root):
            if r["split"]!=split:continue
            path=(ROOT if root.parent==ROOT else root)/r["image"]
            idx=len(paths)
            paths.append(str(path))
            rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            images[idx]=tiles(rgb,r["corners"])
            for i,s in enumerate(chess.SQUARE_NAMES):
                key=idx*64+i
                label=CLASSES.index(r["labels"][s])
                if group=="val":
                    val.append((key,label))
                elif label:
                    dx,dy=r["offset_mm"][s]
                    angle=np.degrees(r["pieces"][s]["yaw_offset_rad"])%360
                    band=int(np.searchsorted(BINS[1:-1],np.hypot(dx,dy)))
                    meta[key]=(label,band,int(angle//90),group)
                    groups[(group,label,i,band) if group=="bal" else (group,band,int(angle//90))].append(key)
                elif root!=ROOT/"add2":
                    empty[group,i].append(key)
    paths=[]
    for d,s,g in [("bias","balanced","bal"),("displaced","train","nat"),("bias","val","val"),("displaced","val","val")]:
        load(DATA/d,s,g)
    wait("add1")
    load(ROOT/"add1","add1","nat")
    np.save(ROOT/"val.npy",val)
    rng=np.random.default_rng(34201)
    neg=np.array([[rng.choice(empty[g,i],500,replace=False) for i in range(64)] for g in ("bal","nat")])
    neg=neg.reshape(128,10,50).transpose(1,0,2).reshape(10,-1)
    np.save(OUT/"empties.npy",neg)
    for pair in (2,3,1):
        if pair==1:
            wait("add2")
            load(ROOT/"add2","add2","nat")
        rng=np.random.default_rng(34210+pair)
        selected=[]
        # Each 25-placement block allocates 5/6/6/4/4, correcting the
        # fractional bands by deterministic rotations over the 768 cells.
        for c in range(1,13):
            for i in range(64):
                allocation=np.zeros(5,dtype=int)
                for j in range(pair):
                    v=np.array([5,6,6,4,4])
                    q=(i+3*c+j)%4
                    if q<2:
                        v[1+q]+=1
                        v[3+q]-=1
                    allocation+=v
                for band,n in enumerate(allocation):
                    selected.extend(rng.choice(groups["bal",c,i,band],n,replace=False))
        for band,fraction in enumerate(P):
            total=round((4-pair)*19200*fraction)
            for q in range(4):
                selected.extend(rng.choice(groups["nat",band,q],total//4,replace=False))
        assert len(set(selected))==len(selected)==76800
        assert Counter(meta[k][1] for k in selected)==Counter({j:int(p*76800) for j,p in enumerate(P)})
        with gzip.open(OUT/f"pair{pair}.csv.gz","wt") as f:
            w=csv.writer(f)
            w.writerow(["index","class","band","quadrant","source"])
            for k in sorted(selected):
                w.writerow([k,*meta[k]])
        images.flush()
        (OUT/f"pair{pair}.ready").touch()
        print(pair,len(paths),flush=True)
    assert len(paths)==len(images)
    (OUT/"paths.json").write_text(json.dumps(paths))


if __name__=="__main__":
    build()
