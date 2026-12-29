"""Paired, image-only predictions and separate chess-assisted scoring."""
import csv
import json
from pathlib import Path
from time import perf_counter

import chess
import cv2
import numpy as np
import torch

from . import localize, recognition
from .autonomous import observe
from .displaced_data import ROOT, BINS
from .recognition import CLASSES, PieceCNN
from .scan import interpret
from .squares import transform

OUT = Path("results/displacement")
NAMES = ("baseline", "candidate")


def models():
    detector, _ = localize.load()
    nets = {}
    for name in NAMES:
        net = PieceCNN()
        net.load_state_dict(torch.load(OUT/f"{name}.pt", map_location="cpu", weights_only=True))
        nets[name] = net.eval()
    return detector, nets


def predict(rgb, detector, nets, reverse):
    start = perf_counter()
    quad, _ = localize.refine(rgb, localize.corners(detector, rgb))
    pose_ms = 1000*(perf_counter()-start)
    outputs = {}
    for name in (NAMES[::-1] if reverse else NAMES):
        start = perf_counter()
        probs = localize.classify(nets[name], rgb, quad)
        outputs[name] = probs, 1000*(perf_counter()-start)
    return quad, pose_ms, outputs


def diagnostics(path, rgb, quad, dest):
    h = transform(quad, 24)
    h[:2] += 4*h[2]
    rect = cv2.warpPerspective(rgb, h, (200,200))
    assert cv2.imwrite(str(dest/"rect.png"), rect[:,:,::-1])
    assert cv2.imwrite(str(dest/"camera.png"), rgb[:,:,::-1])
    # Project every visible source pixel to measure how much falls outside the crop.
    mask = cv2.imread(str(path.with_suffix(".png")), 0)
    y,x = np.nonzero(mask)
    points = cv2.perspectiveTransform(np.float32(np.c_[x,y])[None],h)[0]
    ids = mask[y,x]
    pieces = cv2.warpPerspective(mask,h,(200,200),flags=cv2.INTER_NEAREST)
    for i, crop in enumerate(recognition.tiles(rgb,quad)):
        u,v = (i%8)*24,(7-i//8)*24
        assert np.array_equal(crop, rect[v:v+32,u:u+32])
        targets = points[ids==i+1]-[u,v]
        clipped = float(np.mean(np.any((targets<-.5)|(targets>=31.5),axis=1))) if len(targets) else None
        sub = pieces[v:v+32,u:u+32]
        yield crop, clipped, int(np.sum((sub>0)&(sub!=i+1)))


def write_csv(path, rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def evaluate(root, folder, detector, nets, detailed):
    folder.mkdir(exist_ok=False)
    frames, squares, rejected = [], [], {}
    records = [r for r in map(json.loads,open(root/"labels.jsonl")) if r["split"]=="test"]
    for index, r in enumerate(records):
        path = root/r["image"]
        rgb = cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        try:
            if not frames:
                for _ in range(3):
                    predict(rgb,detector,nets,False)
            quad, pose_ms, outputs = predict(rgb,detector,nets,index%2)
        except localize.BoardUncertain as e:
            rejected[path.stem] = str(e)
            continue
        # Freeze independent predictions before using any labels, masks or history.
        labels = np.array([r["labels"][s] for s in chess.SQUARE_NAMES])
        before = chess.Board()
        for move in r["moves"][:-1]:
            before.push_uci(move)
        actual = r["moves"][-1]
        assert before.is_legal(chess.Move.from_uci(actual))
        dest = folder/path.stem
        if detailed:
            dest.mkdir()
            info = list(diagnostics(path,rgb,quad,dest))
        for name in NAMES:
            probs, cnn_ms = outputs[name]
            guessed = np.array(list(CLASSES))[probs.argmax(1)]
            suggestion, _, assisted = observe((detector,nets[name]),rgb,before)
            assert assisted["pieces"] == interpret(probs)["pieces"]
            state = np.array(list(assisted["occupancy"].values()))
            truth = np.array([r["occupancy"][s] for s in chess.SQUARE_NAMES])
            valid = labels!="."
            exact = guessed==labels
            frames.append(dict(frame=path.stem,model=name,pose_ms=pose_ms,cnn_ms=cnn_ms,
                total_ms=pose_ms+cnn_ms,corner_error_px=np.linalg.norm(quad-r["corners"],axis=1).mean(),
                correct=exact.sum(),occupied=valid.sum(),pieces=exact[valid].sum(),
                binary=((state!=".")==valid).sum(),color=(state[valid]==truth[valid]).sum(),
                grouped=(state==truth).sum(),perfect=int(exact.all()),move=actual,
                suggestion=suggestion or "",floor=assisted["occupancy_floor"],
                result="correct" if suggestion==actual else "wrong" if suggestion else "abstain"))
            if not detailed:
                continue
            for i,s in enumerate(chess.SQUARE_NAMES):
                crop,clip,foreign = info[i]
                edges = int(i%8 in (0,7))+int(i//8 in (0,7))
                neighbors = " ".join(t+":"+r["labels"][t] for j,t in enumerate(chess.SQUARE_NAMES)
                    if chess.square_distance(i,j)==1 and r["labels"][t]!=".")
                row = dict(frame=path.stem,model=name,square=s,true=labels[i],pred=guessed[i],
                    confidence=float(probs[i].max()),correct=int(exact[i]),group=state[i],
                    position=("center","edge","corner")[edges],neighbors=neighbors,
                    foreign_px=foreign,clipped=clip,dx=None,dy=None,radius=None,band=None,yaw=None)
                if valid[i]:
                    dx,dy = r["offset_mm"][s]
                    radius = np.hypot(dx,dy)
                    row.update(dx=dx,dy=dy,radius=radius,band=int(np.searchsorted(BINS,radius,side="right")-1),
                               yaw=np.degrees(r["pieces"][s]["yaw_offset_rad"])%360)
                if not exact[i]:
                    assert cv2.imwrite(str(dest/f"{s}.png"),crop[:,:,::-1])
                squares.append(row)
    write_csv(folder/"frames.csv",frames)
    if detailed:
        write_csv(folder/"squares.csv",squares)
        write_csv(folder/"errors.csv",[x for x in squares if not x["correct"]])
    (folder/"rejects.json").write_text(json.dumps(rejected))
    print(folder,len(records),len(rejected))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    detector, nets = models()
    evaluate(ROOT, OUT/"paired",detector,nets,True)
    evaluate(recognition.ROOT, OUT/"legacy",detector,nets,False)
