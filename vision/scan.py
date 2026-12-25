"""Read a board from RGB only. Optionally match against a prior confirmed FEN."""
import argparse
import json
from pathlib import Path

import chess
import cv2
import numpy as np
from checkmate.perceive import moves_matching
from .localize import load, recognize, BoardUncertain
from .recognition import CLASSES
from .squares import transform


def interpret(probs,previous=None):
    labels={sq:CLASSES[j] for sq,j in zip(chess.SQUARE_NAMES,probs.argmax(1))}
    grouped=np.column_stack((probs[:,0],probs[:,1:7].sum(1),probs[:,7:].sum(1)))
    occupancy={sq:".wb"[j] for sq,j in zip(chess.SQUARE_NAMES,grouped.argmax(1))}
    result=dict(pieces=labels,occupancy=occupancy,occupancy_floor=float(grouped.max(1).min()),
                confidence=dict(zip(chess.SQUARE_NAMES,probs.max(1).tolist())),
                review=[sq for sq,p in zip(chess.SQUARE_NAMES,probs.max(1)) if p<.8])
    if previous is not None:
        candidates=moves_matching(previous.copy(),occupancy)
        result["candidates"]=[m.uci() for m in candidates]
        result["suggestion"]=None
        if len(candidates)==1 and grouped.max(1).min()>=.8:
            result["suggestion"]=candidates[0].uci()
    return result


def overlay(rgb,quad):
    """Show the fitted lattice in the original camera frame."""
    out=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    grid=np.float32([[(32*x-.5,32*y-.5) for x in range(9)] for y in range(9)])
    pts=cv2.perspectiveTransform(grid,np.linalg.inv(transform(quad))).round().astype(np.int32)
    for row in [*pts,*pts.transpose(1,0,2)]:
        cv2.polylines(out,[row.copy()],False,(102,233,152),1,cv2.LINE_AA)
    for pos,label in zip(quad.round().astype(int),["a8","h8","h1","a1"]):
        cv2.circle(out,pos,5,(35,205,255),-1,cv2.LINE_AA)
        xy=(int(pos[0]-10),int(pos[1]+(-10 if label[1]=="8" else 22)))
        for color,width in [((30,30,30),4),((255,255,255),1)]:
            cv2.putText(out,label,xy,cv2.FONT_HERSHEY_SIMPLEX,.5,color,width,cv2.LINE_AA)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",nargs="?",type=Path,default=Path("results/markerless/frame.png"))
    p.add_argument("--rotate",type=int,choices=[0,90,180,270],default=0,help="CCW degrees to put White below")
    p.add_argument("--before",help="Previous FEN or 'start' for starting position")
    p.add_argument("--out",type=Path,help="New output directory for grid and JSON")
    p.add_argument("--wide",action="store_true",help="Use the augmented pose model")
    args=p.parse_args()
    bgr=cv2.imread(str(args.image))
    if bgr is None:
        p.error("Cannot read image")
    rgb=np.ascontiguousarray(np.rot90(bgr[:,:,::-1],args.rotate//90))
    try:
        raw,quad,n,probs=recognize(load(args.wide),rgb)
    except BoardUncertain as error:
        raise SystemExit(f"Rescan: {error}")
    before=None
    if args.before:
        before=chess.Board() if args.before=="start" else chess.Board(args.before)
        if not before.is_valid():
            p.error("Invalid prior position")
    result=interpret(probs,before)
    result.update(rotation_ccw=args.rotate,raw=raw.tolist(),corners=quad.tolist(),inliers=n)
    print(f"{n}/49 grid intersections verified. Uppercase is White.")
    for rank in "87654321":
        print(rank," ".join(result['pieces'][f+rank] for f in "abcdefgh"))
    print("  a b c d e f g h")
    print("Review (<80%):",", ".join(result["review"]) or "none")
    if before is not None:
        print("Move suggestion:",result["suggestion"] or "uncertain, verify manually")
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
        if not cv2.imwrite(str(args.out/"grid.png"),overlay(rgb,quad)):
            raise OSError("Could not write overlay")
        (args.out/"prediction.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
