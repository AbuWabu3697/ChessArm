"""One-board Ultralytics YOLO Pose. Pixel coordinates use the OpenCV centre convention."""
import argparse
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch
from .recognition import ROOT

os.environ.setdefault("YOLO_OFFLINE","true")
os.environ.setdefault("YOLO_CONFIG_DIR",str(Path("vision/models/config").resolve()))
from ultralytics.nn.tasks import PoseModel
from ultralytics.cfg import get_cfg

SIZE=96
WEIGHTS=Path("vision/models/board.pt")


def pose_row(corners,width,height):
    p=(np.asarray(corners,dtype=float)+.5)/[width,height]
    if p.shape!=(4,2) or not ((p>=0)&(p<=1)).all():
        raise ValueError("Expected four in-frame corners")
    lo,hi=p.min(0),p.max(0)
    return np.r_[0,(lo+hi)/2,hi-lo,np.c_[p,np.full(4,2)].ravel()]


def export(root):
    root.mkdir(parents=True,exist_ok=False)
    for part in ("images","labels"):
        for split in ("train","val","test"):
            (root/part/split).mkdir(parents=True)
    for r in map(json.loads,(ROOT/"labels.jsonl").read_text().splitlines()):
        path=Path(r["image"])
        h,w=cv2.imread(str(ROOT/path)).shape[:2]
        row=pose_row(r["corners"],w,h)
        shutil.copyfile(ROOT/path,root/"images"/path)
        (root/"labels"/path.with_suffix(".txt")).write_text(" ".join(f"{n:.9g}" for n in row)+"\n")
    (root/"board.yaml").write_text(f"path: {root.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [board]\nkpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\n")


def model():
    net=PoseModel(str(Path(__file__).with_name('board_pose.yaml')),verbose=False)
    net.args=get_cfg()
    net.args.pose=24.
    net.kpt_oks_sigmas=[.11]*4
    return net


def resize(rgb):
    return cv2.resize(rgb,(SIZE,SIZE),interpolation=cv2.INTER_AREA)


def dataset(split):
    images,rows=[],[]
    for r in map(json.loads,(ROOT/"labels.jsonl").read_text().splitlines()):
        if r["split"]!=split:
            continue
        im=cv2.imread(str(ROOT/r["image"]))
        images.append(resize(im[:,:,::-1]))
        rows.append(pose_row(r["corners"],im.shape[1],im.shape[0]))
    x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255
    return x,torch.tensor(np.array(rows),dtype=torch.float32)


@torch.no_grad()
def detect(net,x):
    raw=net(x)[0].transpose(1,2)
    top=raw[torch.arange(len(x)),raw[:,:,4].argmax(1)]
    return top[:,5:].reshape(-1,4,3)[:,:,:2]/SIZE,top[:,4]


def train(epochs,output):
    torch.set_num_threads(3)
    torch.manual_seed(42)
    x,y=dataset("train")
    vx,vy=dataset("val")
    net=model()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00015)
    best=float("inf")
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(len(x)).split(32):
            truth=y[idx]
            batch=dict(img=x[idx],cls=truth[:,:1],bboxes=truth[:,1:5],
                       batch_idx=torch.arange(len(idx)),keypoints=truth[:,5:].reshape(-1,4,3))
            opt.zero_grad(set_to_none=True)
            loss,_=net.loss(batch)
            loss.sum().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),10)
            opt.step()
        schedule.step()
        net.eval()
        pts,score=detect(net,vx)
        error=float((pts-vy[:,5:].reshape(-1,4,3)[:,:,:2]).norm(dim=-1).mean())*448
        print(epoch+1,"px",round(error,3),"score",round(float(score.mean()),3),flush=True)
        if error<best:
            best=error
            output.parent.mkdir(exist_ok=True,parents=True)
            torch.save(net.state_dict(),output.with_suffix('.tmp'))
            output.with_suffix('.tmp').replace(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export',type=Path)
    p.add_argument('--epochs',type=int,default=45)
    p.add_argument('--output',type=Path,default=WEIGHTS)
    a=p.parse_args()
    if a.export:
        export(a.export)
    else:
        train(a.epochs,a.output)
