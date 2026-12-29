"""Matched train budget and validation-only selection. Supports independent runs."""
import argparse,json,time
import cv2
import numpy as np
import torch
from torch import nn
from .bias_audit import OUT,ROOT,CL
from .recognition import PieceCNN,tiles
import chess


def read_data(split,root):
    # Stop after the complete partition, even when later splits are still rendering.
    size=320 if split=="val" else 3200
    images=np.empty((size,64,32,32,3),np.uint8)
    labels=np.empty((size,64),np.int64)
    i=0
    with (root/"labels.jsonl").open() as manifest:
        for line in manifest:
            r=json.loads(line)
            if r["split"]!=split:
                continue
            rgb=cv2.cvtColor(cv2.imread(str(root/r["image"])),cv2.COLOR_BGR2RGB)
            images[i]=tiles(rgb,r["corners"])
            labels[i]=[CL.index(r["labels"][s]) for s in chess.SQUARE_NAMES]
            i+=1
            if i==size:
                break
    assert i==size
    return torch.from_numpy(images.reshape(-1,32,32,3)),torch.from_numpy(labels.ravel())


class VisualOnly(PieceCNN):
    def __init__(self):
        super().__init__()
        # Preserve all initial weights shared with C. No xy lookup in forward.
        old=self.head[0]
        layer=nn.Linear(256,96)
        with torch.no_grad():
            layer.weight.copy_(old.weight[:,:256])
            layer.bias.copy_(old.bias)
        self.head[0]=layer
        del self.xy

    def forward(self,x,squares=None):
        return self.head(self.features((x.float().permute(0,3,1,2)-128)/64))


def train(name,seed,threads):
    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    tag=name if seed==42 else f"{name}{seed}"
    log=OUT/f"{tag}.jsonl"
    target=OUT/f"{tag}.pt"
    if target.exists() or log.exists():
        raise FileExistsError(tag)
    model=(VisualOnly() if name=="D" else PieceCNN()).to(memory_format=torch.channels_last)
    order=torch.Generator().manual_seed(seed+500)
    split="control" if name=="U" else "balanced"
    if not (ROOT/split/"ready").exists():
        raise RuntimeError(f"Missing {split} data")
    x,y=read_data(split,ROOT)
    vx,vy=read_data("val",ROOT)
    occ,empty=torch.where(y!=0)[0],torch.where(y==0)[0]
    assert len(occ)==76800 and len(empty)==128000
    # Keep all occupied pieces. Draw one class worth of negatives, 100 per square.
    groups=[empty[empty%64==i] for i in range(64)]
    assert all(len(g)==2000 for g in groups)
    freq=y.bincount().float()
    freq[0]=6400
    loss=nn.CrossEntropyLoss(weight=freq.pow(-.4))
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    epochs=10
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0002)
    best=float("inf")
    start=time.monotonic()
    with log.open("x") as out:
        for e in range(1,epochs+1):
            negatives=torch.cat([g[torch.randperm(len(g),generator=order)[:100]] for g in groups])
            idx=torch.cat([occ,negatives]).sort().values
            model.train()
            correct=0
            total=weight=0.
            for i in idx[torch.randperm(len(idx),generator=order)].split(256):
                opt.zero_grad(set_to_none=True)
                logits=model(x[i],i%64)
                batch=loss(logits,y[i])
                batch.backward()
                opt.step()
                w=loss.weight[y[i]].sum().item()
                total+=batch.item()*w
                weight+=w
                correct+=(logits.detach().argmax(1)==y[i]).sum().item()
            schedule.step()
            model.eval()
            with torch.no_grad():
                val=torch.cat([model(vx[i],i%64) for i in torch.arange(len(vy)).split(256)])
                # Same validation criterion for U/C/D, equal contribution per class.
                val_loss=nn.functional.cross_entropy(val,vy,weight=vy.bincount().float().reciprocal()).item()
                hits=val.argmax(1)==vy
                if val_loss<best:
                    torch.save(model.state_dict(),target.with_suffix(".tmp"))
                    target.with_suffix(".tmp").replace(target)
                    best,selected=val_loss,e
                rec=dict(epoch=e,seed=seed,seconds=time.monotonic()-start,train_loss=total/weight,
                         train_accuracy=correct/len(idx),val_loss=val_loss,val_accuracy=hits.float().mean().item(),
                         val_occupied=hits[vy!=0].float().mean().item(),selected=selected)
                print(json.dumps(rec),file=out,flush=True)
                print(tag,e,round(rec["val_occupied"],4),round(rec["seconds"]),flush=True)
                if e-selected>=3:
                    break


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name",choices="CDU")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    train(args.name,args.seed,args.threads)
