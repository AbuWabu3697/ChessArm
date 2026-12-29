"""Paired MuJoCo renders. Run from the project root."""
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np

from .generate_dataset import init, save, square_xy

ROOT = Path("vision/data/displaced")
BINS = [0, 2, 5, 8, 10, 12]
SEEDS = dict(train=12001, val=12002, test=12003)
# Enclosing radii (mm) for both visual STL and contact cylinders, rounded up.
RADII = dict(p=7.51, n=9.11, b=8.51, r=8.51, q=9.51, k=10.01)


def fresh(old):
    rng = random.Random(12004)
    seen = {r["fen"].split()[0] for r in old}
    seeds = {r["seed"] for r in old}
    count = 0
    while count < 200:
        b = chess.Board()
        for _ in range(rng.randint(5, 120)):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        seed = rng.getrandbits(32)
        if b.board_fen() in seen or seed in seeds:
            continue
        seen.add(b.board_fen())
        seeds.add(seed)
        count += 1
        yield dict(split="test", game=10000+count, ply=b.ply(), fen=b.fen(),
                   moves=[m.uci() for m in b.move_stack], seed=seed)


def assign(board, bands, rng):
    # Keep the assigned band even when a collision requires a new direction.
    items = list(board.piece_map().items())
    for _ in range(100):
        occupied, result = [], {}
        for i in rng.permutation(len(items)):
            sq, piece = items[i]
            radius = RADII[piece.symbol().lower()]
            center = square_xy(sq)*1000
            lo, hi = BINS[bands[i]:bands[i]+2]
            for _ in range(100):
                angle = rng.uniform(0, 2*np.pi)
                right, up = rng.uniform(lo, hi)*np.array([np.cos(angle), np.sin(angle)])
                x, y = center + [up, -right]
                if all((x-a)**2+(y-b)**2 >= (radius+r)**2 for a,b,r in occupied):
                    occupied.append((x, y, radius))
                    result[chess.square_name(sq)] = [right, up]
                    break
            else:
                break
        else:
            return result
    raise RuntimeError(board.fen())


def main():
    old = list(map(json.loads, open("vision/data/boards/labels.jsonl")))
    ROOT.mkdir(exist_ok=False)
    jobs = []
    for split, seed in SEEDS.items():
        (ROOT/split).mkdir()
        rng = np.random.default_rng(seed)
        rows = list(fresh(old)) if split == "test" else [
            {k:r[k] for k in ("split","game","ply","fen","moves","seed")}
            for r in old if r["split"] == split]
        boards = [chess.Board(r["fen"]) for r in rows]
        n = sum(len(b.piece_map()) for b in boards)
        cuts = np.rint(n*np.array([0,.2,.45,.7,.85,1])).astype(int)
        bands = rng.permutation(np.repeat(np.arange(5), np.diff(cuts)))
        j = 0
        for row, board in zip(rows, boards):
            row["offset_mm"] = assign(board, bands[j:], rng)
            j += len(row["offset_mm"])
            if split == "test":
                row["mask_path"] = str(ROOT/split/f"{len(jobs):05}.png")
            jobs.append((ROOT,len(jobs),row))
    assert len({j[2]["seed"] for j in jobs}) == len(jobs)
    with ProcessPoolExecutor(3, initializer=init, initargs=(448,)) as pool, (ROOT/"labels.jsonl").open("x") as out:
        for i, row in enumerate(pool.map(save,jobs)):
            if row["split"] != "test":
                assert row["style"] == old[i]["style"]
                assert all(p["yaw_offset_rad"] == old[i]["pieces"][s]["yaw_offset_rad"]
                           for s,p in row["pieces"].items())
            print(json.dumps(row), file=out, flush=True)
            if (i+1)%50 == 0:
                print(i+1, flush=True)
    (ROOT/"config.json").write_text(json.dumps(dict(size=448,count=len(jobs),seeds=SEEDS)))


if __name__ == "__main__":
    main()
