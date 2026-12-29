"""Train without passing board metadata to the visual-only forward method."""
import argparse,csv,gzip,json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from .hybrid_data import OUT,ROOT
from .bias_train import PieceCNN,VisualOnly


class Pixels(VisualOnly):
    def forward(self,x):
        return super().forward(x)


def predict(net,x,idx):
    return net(x) if isinstance(net,VisualOnly) else net(x,idx%64)


def train(number,seed=42):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    net=(PieceCNN() if number<=3 else Pixels()).to(memory_format=torch.channels_last)
    name=f"H{number}"+("" if seed==42 else f"_{seed}")
    pair=(number-1)%3+1
    for _ in range(600):
        if (OUT/f"pair{pair}.ready").exists():break
        time.sleep(2)
    with gzip.open(OUT/f"pair{pair}.csv.gz","rt") as f:
        samples=np.loadtxt(f,delimiter=",",skiprows=1,dtype=int,usecols=(0,1))
    frames=np.load(ROOT/"tiles.npy",mmap_mode="c").reshape(-1,32,32,3)
    occ=torch.tensor(samples[:,0])
    y=torch.zeros(len(frames),dtype=torch.long)
    y[occ]=torch.tensor(samples[:,1])
    empty=torch.from_numpy(np.load(OUT/"empties.npy"))
    vi,vy=torch.from_numpy(np.load(ROOT/"val.npy")).T
    # Compact to just the sampled rows for this run.
    x=torch.from_numpy(frames)
    sampler=torch.Generator().manual_seed(seed+500)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,10,eta_min=.0002)
    freq=y[occ].bincount().float()
    freq[0]=6400
    loss=nn.CrossEntropyLoss(weight=freq.pow(-.4))
    best=float("inf")
    path=OUT/f"{name}.pt"
    if path.exists():raise FileExistsError(path)
    start=time.monotonic()
    with (OUT/f"{name}.jsonl").open("x") as log:
        for e in range(1,11):
            idx=torch.cat((occ,empty[e-1]))
            net.train()
            correct=0
            total=weight=0.
            for i in idx[torch.randperm(len(idx),generator=sampler)].split(256):
                opt.zero_grad(set_to_none=True)
                logits=predict(net,x[i],i)
                batch=loss(logits,y[i])
                batch.backward()
                opt.step()
                w=loss.weight[y[i]].sum().item()
                total+=batch.item()*w
                weight+=w
                correct+=(logits.detach().argmax(1)==y[i]).sum().item()
            schedule.step()
            net.eval()
            with torch.no_grad():
                val=torch.cat([predict(net,x[i],i) for i in vi.split(256)])
                vl=nn.functional.cross_entropy(val,vy,weight=vy.bincount().float().reciprocal()).item()
                hits=val.argmax(1)==vy
                if vl<best:
                    best,selected=vl,e
                    torch.save(net.state_dict(),path.with_suffix(".tmp"))
                    path.with_suffix(".tmp").replace(path)
                rec=dict(epoch=e,seed=seed,seconds=time.monotonic()-start,train_loss=total/weight,
                         train_accuracy=correct/len(idx),val_loss=vl,val_accuracy=hits.float().mean().item(),
                         val_occupied=hits[vy!=0].float().mean().item(),selected=selected)
                print(json.dumps(rec),file=log,flush=True)
                print(name,e,round(rec["val_occupied"],4),round(rec["seconds"]),flush=True)
                if e-selected>=3:break
    (OUT/f"{name}.done").touch()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("numbers",type=int,nargs="*",default=[2,5,1,4,3,6])
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    with ProcessPoolExecutor(3) as pool:
        jobs=[pool.submit(train,n,a.seed) for n in a.numbers]
        for j in jobs:j.result()
