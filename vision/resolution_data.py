"""Supplement the original legal renders and reserve two fresh final partitions."""
from concurrent.futures import ProcessPoolExecutor
import json,random,hashlib,gzip,sys
from .bias_data import CL,LIMITS
from pathlib import Path
import chess
import numpy as np
from .bias_data import init,gen,layouts
from .displaced_data import assign

DATA=Path("vision/data")
ROOT=DATA/"resolution"
OUT=Path("results/resolution")
P=[.2,.25,.25,.15,.15]


def rows(root):
    with (root/"labels.jsonl").open() as f:
        yield from map(json.loads,f)


def generate():
    with gzip.open("results/hybrid/manifest.jsonl.gz","rt") as f:
        old=[(r["fen"].split()[0],r["sha256"],r.get("seed")) for r in map(json.loads,f)]
    seen,images,seeds=map(set,zip(*old))
    ROOT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2,initializer=init) as pool:
        for part,count,seed in [("newLegal",200,44104),("newSynthetic",320,44105)]:
            folder=ROOT/part
            if (folder/"ready").exists():
                for r in rows(folder):
                    seen.add(r["fen"].split()[0])
                    images.add(r["sha256"])
                    seeds.add(r["seed"])
                continue
            folder.mkdir(exist_ok=True)
            jobs=[]
            rng=random.Random(seed)
            rng2=np.random.default_rng(seed+100)
            templates=layouts(5,seed)
            bags={}
            for i in range(count):
                if part=="newSynthetic":
                    b=chess.Board(None)
                    for sq,symbol in next(templates).items():
                        b.set_piece_at(sq,chess.Piece.from_symbol(symbol))
                    bands=[bags.setdefault((sq,p.symbol()),rng2.permutation([0,0,1,1,2,2,3,4,rng2.choice([1,2]),rng2.choice([3,4])]).tolist()).pop()
                           for sq,p in b.piece_map().items()]
                else:
                    while True:
                        b=chess.Board()
                        for _ in range(rng.randint(5,120)):
                            if b.is_game_over():
                                break
                            b.push(rng.choice(list(b.legal_moves)))
                        if b.board_fen() not in seen:
                            break
                    bands=rng2.choice(5,len(b.piece_map()),p=P)
                assert b.board_fen() not in seen
                seen.add(b.board_fen())
                jobs.append((ROOT,i,dict(mask_path=str(folder/f"{i:05}.png"),split=part,seed=seed*10000+i,fen=b.fen(),moves=[m.uci() for m in b.move_stack],
                                         offset_mm=assign(b,bands,rng2))))
            with (folder/"labels.jsonl").open("x") as out:
                for j,r in enumerate(pool.map(gen.save,jobs),1):
                    r["sha256"]=hashlib.sha256((ROOT/r["image"]).read_bytes()).hexdigest()
                    assert r["sha256"] not in images and r["seed"] not in seeds
                    images.add(r["sha256"])
                    seeds.add(r["seed"])
                    print(json.dumps(r,separators=(",",":")),file=out)
                    if j%100==0: print(part,j,flush=True)
            (folder/"ready").touch()



def large():
    board=chess.Board(None)
    for i,c in enumerate("".join(c*n for c,n in zip(CL[1:],LIMITS))):
        board.set_piece_at(i,chess.Piece.from_symbol(c))
    gen.scene=gen.DatasetScene(896,board)


def higher():
    dest=ROOT/"camera896"
    dest.mkdir(exist_ok=True)
    jobs=[(ROOT,i,dict(r,split="camera896")) for i,r in enumerate(rows(ROOT/"newLegal"))]
    with ProcessPoolExecutor(2,initializer=large) as pool,(dest/"labels.jsonl").open("x") as f:
        for (_,_,r),a in zip(jobs,pool.map(gen.save,jobs)):
            assert all(np.allclose(a["pieces"][s]["xyz"],v["xyz"]) and a["pieces"][s]["yaw_offset_rad"]==v["yaw_offset_rad"] for s,v in r["pieces"].items())
            a["sha256"]=hashlib.sha256((ROOT/a["image"]).read_bytes()).hexdigest()
            print(json.dumps(a),file=f)


if __name__=="__main__":
    generate()
    if not (ROOT/"camera896/labels.jsonl").exists():higher()
