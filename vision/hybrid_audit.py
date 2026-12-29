"""Check split isolation, replay legal histories and record achieved distributions."""
import hashlib,json,gzip
from collections import Counter
import numpy as np
import chess
from .hybrid_data import ROOT,DATA,OUT,rows
from .bias_metrics import read,write
from .bias_eval import CL,SQUARES
from .displaced_data import RADII,square_xy


def main():
    splits=[(DATA/"boards",{"train":"train","val":"val","test":"reg"}),
            (DATA/"displaced",{"train":"train","val":"val","test":"reg"}),
            (DATA/"bias",dict(balanced="train",control="train",val="val",legal="reg",synthetic="reg",probe="reg")),
            (DATA/"bias/d5",dict(d5="reg"))]
    for s,t in zip(("add1","add2","tune","finalLegal","finalSynthetic"),("train","train","val","finalL","finalS")):
        splits.append((ROOT/s,{s:t}))
    paths=json.loads((OUT/"paths.json").read_text())
    positions,seeds,images,info={},{},{},{}
    counts=Counter()
    gap=100.
    with gzip.open(OUT/"manifest.jsonl.gz","wt") as f:
        for d,groups in splits:
            for r in rows(d):
                split=groups[r["split"]]
                path=(ROOT if d.parent==ROOT else d.parent if d.name=="d5" else d)/r["image"]
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                b=chess.Board(r["fen"])
                for attr,mapping in ((b.board_fen(),positions),(digest,images),(r.get("seed"),seeds)):
                    if attr is not None:
                        assert mapping.setdefault(attr,split)==split,(path,attr,split,mapping[attr])
                if r["moves"]:
                    replay=chess.Board(r.get("before",chess.STARTING_FEN))
                    for m in r["moves"]:replay.push_uci(m)
                    assert replay.board_fen()==b.board_fen()
                if d.parent==ROOT:
                    xy,rad=[],[]
                    for s,p in r["pieces"].items():
                        x,y=r["offset_mm"][s]
                        v=1000*np.array(p["xyz"][:2])
                        assert np.allclose(v-1000*square_xy(chess.parse_square(s)),[y,-x]) and np.hypot(x,y)<=12
                        xy.append(v)
                        rad.append(RADII[p["symbol"].lower()])
                    gaps=np.linalg.norm(np.array(xy)[:,None]-xy,axis=2)-np.add.outer(rad,rad)
                    np.fill_diagonal(gaps,np.inf)
                    gap=min(gap,gaps.min())
                    assert gap>=0
                info[str(path)]=(split,b)
                counts[split]+=1
                print(json.dumps(dict(path=str(path),partition=split,sha256=digest,**r),separators=(",",":")),file=f)
    negatives=np.load(OUT/"empties.npy")
    assert len(np.unique(negatives))==64000
    for a in negatives:
        assert (np.bincount(a%64)==100).all()
        for k in a:
            split,b=info[paths[k//64]]
            assert split=="train" and not b.piece_at(k%64)
    hist=[]
    for pair in range(1,4):
        selected=read(OUT/f"pair{pair}.csv.gz")
        assert len({r["index"] for r in selected})==len(selected)==76800
        stats=Counter()
        for r in selected:
            k=int(r["index"])
            label=CL[int(r["class"])]
            part,b=info[paths[k//64]]
            assert part=="train" and b.piece_at(k%64).symbol()==label
            stats[r["source"],label,SQUARES[k%64],int(r["band"]),int(r["quadrant"])]+=1
        for g in ["nat","bal"]:
            for c in CL[1:]:
                for s in SQUARES:
                    freq=np.array([[stats[g,c,s,j,q] for q in range(4)] for j in range(5)])
                    if g=="bal":assert freq.sum()==pair*25
                    hist.append(dict(pair=pair,source=g,piece=c,square=s,count=freq.sum(),
                        **{f"band{i}":v for i,v in enumerate(freq.sum(1))},**{f"yaw{i}":v for i,v in enumerate(freq.sum(0))}))
    write(OUT/"distribution.csv",hist)
    print(json.dumps(dict(counts=counts,images=len(images),layouts=len(positions),min_clearance_mm=gap,cross_split_duplicates=0),indent=2))


if __name__=="__main__":main()
