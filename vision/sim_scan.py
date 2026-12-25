"""Execute one scripted move, then infer it from the overhead image."""
import argparse
from pathlib import Path
import chess
import cv2
from checkmate.plan import plan
from .camera import SimCamera,SIM
from .localize import load,recognize,BoardUncertain
from .scan import interpret,overlay
import sys
sys.path.insert(0,str(SIM))
from sim_arm import SimArm


def demo(uci,out=None):
    before=chess.Board()
    move=before.parse_uci(uci)
    sim=SimArm(before)
    sim.connect()
    camera=SimCamera(sim.model,sim.data)
    try:
        for step in plan(before,move):
            status=sim.do(step)
            if not status.ok:
                raise RuntimeError(status.reason)
        sim.park()
        rgb=camera.read()
    finally:
        camera.close()
        sim.disconnect()
    # The scan receives only RGB and the last confirmed position.
    _,quad,n,probs=recognize(load(),rgb)
    report=interpret(probs,before)
    if out:
        out.mkdir(parents=True,exist_ok=False)
        cv2.imwrite(str(out/"frame.png"),rgb[:,:,::-1])
        cv2.imwrite(str(out/"grid.png"),overlay(rgb,quad))
    print("Grid inliers",n,"Candidates",report["candidates"],"Suggestion",report["suggestion"])
    print("Piece identities to review",report["review"])
    if report["suggestion"]!=move.uci():
        raise BoardUncertain("No verified suggestion. Keep last confirmed state.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("move",nargs="?",default="e2e4")
    parser.add_argument("--out",type=Path)
    a=parser.parse_args()
    try:
        demo(a.move,a.out)
    except (BoardUncertain,ValueError) as error:
        raise SystemExit(str(error))
