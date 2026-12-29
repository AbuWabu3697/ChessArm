"""Same physical placement pipeline with balanced and frequency-weighted assignments."""
import csv,json,random
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import chess
import numpy as np
from . import generate_dataset as gen
from .bias_audit import OUT,ROOT,CL
from .displaced_data import assign

LIMITS=[9,4,4,4,4,4]*2
SEEDS=dict(val=23101,balanced=23102,control=23103,synthetic=23104,legal=23105,probe=23106)


def init():
    inventory=chess.Board(None)
    for sq,c in enumerate("".join(c*n for c,n in zip(CL[1:],LIMITS))):
        inventory.set_piece_at(sq,chess.Piece.from_symbol(c))
    gen.scene=gen.DatasetScene(448,inventory)


def layouts(blocks,seed):
    # Each slot of a shuffled template visits each square exactly once per block.
    rng=np.random.default_rng(seed)
    for k in range(blocks):
        copies=(1,3,2,2,2)[k%5]
        pieces=rng.permutation(list(CL[1:])*copies)
        order=rng.permutation(64)
        for shift in range(64):
            yield dict(zip(np.roll(order,shift).tolist(),pieces.tolist()))


def synthetic(split):
    rng=np.random.default_rng(SEEDS[split])
    control=split=="control"
    blocks=50 if split in ("balanced","control") else 5
    freq=np.zeros((64,12))
    for row in csv.DictReader(open(OUT/"displaced_distribution.csv")):
        if row["square"]!="all" and row["class"]!=".":
            freq[chess.parse_square(row["square"]),CL.index(row["class"])-1]=int(row["count"])
    bag=np.repeat(np.arange(5),[20,25,25,15,15])
    bands={}
    for i in range(64):
        for c in CL[1:]:
            if blocks==50:
                bands[i,c]=rng.permutation(bag).tolist()
            else:
                bands[i,c]=rng.permutation([0,0,1,1,2,2,3,4,rng.choice([1,2]),rng.choice([3,4])]).tolist()
    for layout in layouts(blocks,SEEDS["balanced"] if control else SEEDS[split]):
        board=chess.Board(None)
        left=np.array(LIMITS)
        for sq,c in layout.items():
            if control:
                weights=(freq[sq]+.1)*(left>0)
                j=rng.choice(12,p=weights/weights.sum())
                left[j]-=1
                c=CL[j+1]
            board.set_piece_at(sq,chess.Piece.from_symbol(c))
        order=[rng.choice(bag) if control else bands[i,p.symbol()].pop()
               for i,p in board.piece_map().items()]
        yield board,assign(board,order,rng),[]


def legal():
    rng=random.Random(SEEDS["legal"])
    offsets=np.random.default_rng(24105)
    for _ in range(120):
        b=chess.Board()
        for _ in range(rng.randint(10,120)):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        bands=offsets.choice(5,len(b.piece_map()),p=[.2,.25,.25,.15,.15])
        yield b,assign(b,bands,offsets),[m.uci() for m in b.move_stack]


def probes():
    for c in CL[1:]:
        for i,s in enumerate(chess.SQUARE_NAMES):
            b=chess.Board(None)
            b.set_piece_at(i,chess.Piece.from_symbol(c))
            yield b,{s:[3.,4.]},[]


def main():
    seen=set()
    seeds=set()
    for d in ("boards","displaced"):
        for r in map(json.loads,open(ROOT.parent/d/"labels.jsonl")):
            seen.add(r["fen"].split()[0])
            seeds.add(r["seed"])
    ROOT.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4,initializer=init) as pool,(ROOT/"labels.jsonl").open("x") as out:
        for split,seed in SEEDS.items():
            (ROOT/split).mkdir()
            jobs=[]
            source=legal() if split=="legal" else probes() if split=="probe" else synthetic(split)
            for i,(b,offsets,moves) in enumerate(source):
                key=b.board_fen()
                assert key not in seen,key
                seen.add(key)
                # Matched styles within the same training partition and within probe class.
                render_seed=(SEEDS["balanced"] if split=="control" else seed)*10000+(i//64 if split=="probe" else i)
                if split!="control" and (split!="probe" or i%64==0):
                    assert render_seed not in seeds
                    seeds.add(render_seed)
                jobs.append((ROOT,i,dict(split=split,seed=render_seed,fen=b.fen(),moves=moves,offset_mm=offsets)))
            for i,row in enumerate(pool.map(gen.save,jobs),1):
                print(json.dumps(row,separators=(",",":")),file=out)
                if i%200==0 or i==len(jobs):
                    out.flush()
                    print(split,i,flush=True)
            (ROOT/split/"ready").touch()


if __name__=="__main__":
    main()
