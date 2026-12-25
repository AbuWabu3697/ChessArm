"""Replay the moves and independently audit every image, label and projection."""
import argparse
from collections import Counter
import json
from pathlib import Path

import chess
import cv2
import numpy as np
from PIL import Image
from .squares import transform, crops


def audit(root):
    config = json.loads((root/"config.json").read_text())
    size = config["size"]
    games, positions, paths = {}, set(), set()
    splits, symbols, occupancy, palettes = Counter(), Counter(), Counter(), Counter()
    minimum = size*size
    with (root/"labels.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            path, split, game = r["image"], r["split"], r["game"]
            assert split in ("train","val","test") and Path(path).parent == Path(split)
            assert path not in paths and games.setdefault(game,split) == split, path
            paths.add(path)
            board = chess.Board()
            for m in r["moves"]:
                board.push_uci(m)
            assert board.fen() == r["fen"] and board.ply() == r["ply"], path
            assert board.board_fen() not in positions, path
            positions.add(board.board_fen())
            with Image.open(root/path) as im:
                assert im.mode == "RGB" and im.size == (size,size), path
                rgb = np.asarray(im)
            assert rgb.std()>10 and crops(rgb,r["corners"]).shape==(64,32,32,3), path
            centers = np.float32([r["centers"][s] for s in chess.SQUARE_NAMES])
            projected = cv2.perspectiveTransform(centers[None],transform(r["corners"]))[0]
            ideal = np.array([(i%8,7-i//8) for i in range(64)])*32+15.5
            assert np.max(abs(projected-ideal)) < .02, path
            assert len(r["pieces"])==len(board.piece_map()), path
            for sq,s in enumerate(chess.SQUARE_NAMES):
                p = board.piece_at(sq)
                symbol = p.symbol() if p else "."
                label = ("w" if p.color else "b") if p else "."
                assert r["labels"][s]==symbol and r["occupancy"][s]==label, (path,s)
                if p:
                    obj = r["pieces"][s]
                    assert obj["symbol"]==symbol and obj["pixels"]>0, (path,s)
                    minimum = min(minimum,obj["pixels"])
                symbols[symbol]+=1
                occupancy[label]+=1
            palettes[r["style"]["palette"]]+=1
            splits[split]+=1
    assert len(paths)==config["count"]==len(list(root.glob("*/*.jpg")))
    return dict(images=len(paths), games=len(games), splits=splits, squares=sum(symbols.values()),
                occupancy=occupancy, symbols=symbols, palettes=palettes, min_visible_pixels=minimum)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,nargs="?",default=Path("vision/data/boards"))
    result = audit(parser.parse_args().root)
    print(json.dumps(result,indent=2))
