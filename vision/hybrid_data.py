"""Supplement the original legal renders and reserve two fresh final partitions."""
from concurrent.futures import ProcessPoolExecutor
import json,random
from pathlib import Path
import chess
import numpy as np
from .bias_data import init,gen,layouts
from .displaced_data import assign

DATA=Path("vision/data")
ROOT=DATA/"hybrid"
OUT=Path("results/hybrid")
P=[.2,.25,.25,.15,.15]


def rows(root):
    with (root/"labels.jsonl").open() as f:
        yield from map(json.loads,f)


def generate():
    old=[DATA/k for k in ("boards","displaced","bias","bias/d5")]
    seen={r["fen"].split()[0] for d in old for r in rows(d)}
    ROOT.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4,initializer=init) as pool:
        for part,count,seed in [("add1",900,34101),("add2",850,34102),("tune",100,34103),
                                ("finalLegal",200,34104),("finalSynthetic",320,34105)]:
            folder=ROOT/part
            folder.mkdir()
            jobs=[]
            rng=random.Random(seed)
            rng2=np.random.default_rng(seed+100)
            templates=layouts(5,seed)
            bags={}
            for i in range(count):
                if part=="finalSynthetic":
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
                jobs.append((ROOT,i,dict(split=part,seed=seed*10000+i,fen=b.fen(),moves=[m.uci() for m in b.move_stack],
                                         offset_mm=assign(b,bands,rng2))))
            with (folder/"labels.jsonl").open("x") as out:
                for j,r in enumerate(pool.map(gen.save,jobs),1):
                    print(json.dumps(r,separators=(",",":")),file=out)
                    if j%100==0: print(part,j,flush=True)
            (folder/"ready").touch()


if __name__=="__main__":
    generate()
