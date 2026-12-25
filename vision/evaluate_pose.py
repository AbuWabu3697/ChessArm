"""Compare oracle corners, raw pose and grid-refined inference on disjoint games."""
import argparse
import json
from collections import Counter
from pathlib import Path

import chess
import cv2
import numpy as np
from .localize import load, corners, refine, classify, BoardUncertain
from .scan import interpret
from .recognition import ROOT, CLASSES


def evaluate(split,models):
    errors,raw_errors,all_ids,all_pred=[],[],[],[]
    total,oracle,raw_correct=0,0,0
    missed={}
    perfect=[]
    moves=Counter()
    occupied=0
    for row in map(json.loads,(ROOT/"labels.jsonl").read_text().splitlines()):
        if row['split']!=split:
            continue
        total+=1
        rgb=cv2.cvtColor(cv2.imread(str(ROOT/row['image'])),cv2.COLOR_BGR2RGB)
        truth=np.asarray([CLASSES.index(row['labels'][s]) for s in chess.SQUARE_NAMES])
        gt=np.float32(row['corners'])
        oracle+=int((classify(models[1],rgb,gt).argmax(1)==truth).sum())
        try:
            raw=corners(models[0],rgb)
            raw_errors.extend(np.linalg.norm(raw-gt,axis=1))
            raw_correct+=int((classify(models[1],rgb,raw).argmax(1)==truth).sum())
            p,_=refine(rgb,raw)
        except BoardUncertain as error:
            missed[row['image']]=str(error)
            continue
        errors.extend(np.linalg.norm(p-gt,axis=1))
        probs=classify(models[1],rgb,p)
        guess=probs.argmax(1)
        previous=chess.Board()
        for move in row["moves"][:-1]:
            previous.push_uci(move)
        prediction=interpret(probs,previous)
        occupied+=sum(prediction["occupancy"][sq]==row["occupancy"][sq] for sq in chess.SQUARE_NAMES)
        if row["moves"]:
            suggestion=prediction["suggestion"]
            moves["abstained" if suggestion is None else
                  "correct" if suggestion==row["moves"][-1] else "wrong"]+=1
        else:
            moves["no_prior_move"]+=1
        all_ids.extend(truth)
        all_pred.extend(guess)
        if np.array_equal(guess,truth):
            perfect.append(row["image"])
    a,b=np.asarray(all_ids),np.asarray(all_pred)
    def stats(values):
        if not len(values):
            return None
        return dict(mean=float(np.mean(values)),p95=float(np.percentile(values,95)),max=float(np.max(values)))
    return dict(split=split,boards=total,accepted=total-len(missed),rejected=missed,
                raw_corner_px=stats(raw_errors),refined_corner_px=stats(errors),
                oracle_correct=oracle,raw_correct=raw_correct,
                refined_correct=int((a==b).sum()),squares=64*total,
                perfect_boards=len(perfect),examples=perfect[:3],
                occupancy_correct=occupied,moves_on_accepted=dict(moves),
                errors=dict(Counter(f"{CLASSES[i]} -> {CLASSES[j]}" for i,j in zip(a,b) if i!=j)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",default="val",choices=["val","test"])
    p.add_argument("--out",type=Path)
    p.add_argument("--wide",action="store_true",help="Use the augmented pose model")
    args=p.parse_args()
    report=json.dumps(evaluate(args.split,load(args.wide)),indent=2)
    print(report)
    if args.out:
        args.out.parent.mkdir(exist_ok=True,parents=True)
        args.out.write_text(report+"\n")
