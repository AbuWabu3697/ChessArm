"""Freeze the 60 historical placements once for all models."""
import csv,json
import chess
import cv2
from .bias_audit import ROOT
from .autonomous import Game,Drop,checked_plan,place_by_hand
from .random_trials import scenario


def main():
    folder=ROOT/"d5"
    folder.mkdir(exist_ok=False)
    with (folder/"labels.jsonl").open("x") as out:
        for r in csv.DictReader(open("results/drop_trials_42.csv")):
            fen,uci=scenario(r["piece"])
            game=Game(None,None,fen=fen)
            try:
                b=game.board.copy()
                move=b.parse_uci(uci)
                drop=Drop(*(float(r[k]) for k in ("right_mm","up_mm","yaw")))
                place_by_hand(game.arm,checked_plan(b,move,game.arm,0),"d5",drop)
                rgb=game.camera.read()
                b.push(move)
                path=f'd5/{int(r["trial"]):03}.png'
                if not cv2.imwrite(str(ROOT/path),rgb[:,:,::-1]):
                    raise IOError(path)
                pieces={chess.square_name(i):dict(symbol=p.symbol(),yaw_offset_rad=0.) for i,p in b.piece_map().items()}
                import math
                pieces["d5"]["yaw_offset_rad"]=-math.radians(drop.yaw)
                print(json.dumps(dict(split="d5",image=path,fen=b.fen(),before=fen,moves=[uci],pieces=pieces,
                                      offset_mm={"d5":[drop.right,drop.up]})),file=out)
            finally:
                game.close()


if __name__=="__main__":
    main()
