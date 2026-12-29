"""13-way piece classification on rectified RGB plus square coordinates."""
import argparse
import json
from pathlib import Path

import chess
import cv2
import numpy as np
import torch
from torch import nn
from .squares import transform

CLASSES = ".PNBRQKpnbrqk"
ROOT = Path("vision/data/boards")
WEIGHTS = Path("vision/models/pieces.pt")


def tiles(rgb, corners):
    # 24 px per square with four pixels of context for overhanging crowns.
    h = transform(corners,24)
    h[:2] += 4*h[2]
    image = cv2.warpPerspective(rgb,h,(200,200))
    return np.stack([image[y:y+32,x:x+32] for y in range(168,-1,-24) for x in range(0,192,24)])


class PieceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Square position helps account for perspective away from the optical axis.
        self.register_buffer("xy",torch.tensor([[(i%8-3.5)/3.5,(i//8-3.5)/3.5] for i in range(64)]))
        layers=[nn.PixelUnshuffle(2)]
        for a,b,stride in [(12,24,1),(24,32,2),(32,40,1),(40,64,2),(64,64,1)]:
            layers.extend([nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.ReLU()])
        self.features=nn.Sequential(*layers,nn.AvgPool2d(2),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(258,96),nn.ReLU(),nn.Linear(96,len(CLASSES)))

    def forward(self,x,squares):
        f=self.features((x.float().permute(0,3,1,2)-128)/64)
        return self.head(torch.cat([f,self.xy[squares]],1))


def read_data(split, root=ROOT):
    images,labels=[],[]
    for r in map(json.loads,(root/'labels.jsonl').read_text().splitlines()):
        if r["split"]!=split:
            continue
        rgb=cv2.cvtColor(cv2.imread(str(root/r["image"])),cv2.COLOR_BGR2RGB)
        images.append(tiles(rgb,r['corners']))
        labels.extend(CLASSES.index(r['labels'][sq]) for sq in chess.SQUARE_NAMES)
    return torch.from_numpy(np.concatenate(images)),torch.tensor(labels)


def train(epochs,output,root=ROOT,history=None):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    x,y=read_data('train',root)
    vx,vy=read_data('val',root)
    net=PieceCNN().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0002)
    loss=nn.CrossEntropyLoss(weight=y.bincount().float().pow(-.4))
    output.parent.mkdir(parents=True,exist_ok=True)
    best=0
    for epoch in range(epochs):
        net.train()
        hits_train = 0
        loss_sum = weight_sum = 0.
        for idx in torch.randperm(len(y)).split(256):
            batch=x[idx]
            opt.zero_grad(set_to_none=True)
            logits=net(batch,idx%64)
            batch_loss = loss(logits,y[idx])
            batch_loss.backward()
            if history:
                weight = loss.weight[y[idx]].sum().item()
                loss_sum += batch_loss.item()*weight
                weight_sum += weight
                hits_train += (logits.detach().argmax(1)==y[idx]).sum().item()
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            val_logits=torch.cat([net(vx[i],i%64) for i in torch.arange(len(vy)).split(256)])
            pred=val_logits.argmax(1)
            hits=pred==vy
            score=float(hits.float().mean())
            print(epoch+1,round(score,5),int(hits.reshape(-1,64).all(1).sum()),flush=True)
            if history:
                record = dict(epoch=epoch+1,train_loss=loss_sum/weight_sum,
                              train_accuracy=hits_train/len(y),val_loss=loss(val_logits,vy).item(),
                              val_accuracy=score,val_occupied=hits[vy!=0].float().mean().item())
                with history.open("a") as f:
                    print(json.dumps(record),file=f)
            if score>best:
                best=score
                torch.save(net.state_dict(),output.with_suffix('.tmp'))
                output.with_suffix('.tmp').replace(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=15)
    parser.add_argument("--output",type=Path,default=WEIGHTS)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--history",type=Path)
    a=parser.parse_args()
    if a.root != ROOT and (a.output.resolve()==WEIGHTS.resolve() or a.output.exists()):
        parser.error("Choose a fresh --output for a new dataset")
    if a.history and a.history.exists():
        parser.error("Choose a new --history path")
    train(a.epochs,a.output,a.root,a.history)
