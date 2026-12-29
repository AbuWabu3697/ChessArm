"""Resolution-only training with restartable state and identical E3 batch schedules."""
import argparse,gzip,json,resource,time
from concurrent.futures import ProcessPoolExecutor
import torch,numpy as np
from torch import nn
from .resolution import network,spec,OUT,CACHE,OLD,NEW
from .hybrid_train import predict


def train(key,seed=42):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    tag=key if seed==42 else f"{key}_{seed}"
    if (OUT/f"{tag}.done").exists():return
    net=network(key).to(memory_format=torch.channels_last)
    size,interpolate,xy,pair=spec(key)
    with gzip.open(OLD/f"pair{pair}.csv.gz","rt") as f:
        samples=np.loadtxt(f,delimiter=",",skiprows=1,dtype=int,usecols=(0,1))
    path=CACHE/("interp.npy" if interpolate else "native.npy")
    if size==32:path="vision/data/hybrid/tiles.npy"
    x=torch.from_numpy(np.load(path,mmap_mode="c").reshape(-1,size,size,3))
    occ=torch.tensor(samples[:,0])
    y=torch.zeros(len(x),dtype=torch.long)
    y[occ]=torch.tensor(samples[:,1])
    empty=torch.from_numpy(np.load(OLD/"empties.npy"))
    vi,vy=torch.from_numpy(np.load("vision/data/hybrid/val.npy")).T
    sampler=torch.Generator().manual_seed(seed+500)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,10,eta_min=.0002)
    freq=y[occ].bincount().float()
    freq[0]=6400
    loss=nn.CrossEntropyLoss(weight=freq.pow(-.4))
    best,elapsed,history=float("inf"),0,[]
    ckpt=OUT/f"{tag}.pt"
    state=CACHE/f"{tag}.resume"
    if state.exists():
        r=torch.load(state,weights_only=True)
        net.load_state_dict(r["net"])
        opt.load_state_dict(r["opt"])
        scheduler.load_state_dict(r["lr"])
        sampler.set_state(r["rng"])
        history,best,selected=r["history"],r["best"],r["selected"]
        elapsed=history[-1]["seconds"]
    elif ckpt.exists():raise FileExistsError(ckpt)
    start=time.monotonic()
    for e in range(len(history)+1,11):
        if history and history[-1]["epoch"]-selected>=3:break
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
        scheduler.step()
        net.eval()
        with torch.no_grad():
            val=torch.cat([predict(net,x[i],i) for i in vi.split(256)])
            vl=nn.functional.cross_entropy(val,vy,weight=vy.bincount().float().reciprocal()).item()
            hits=val.argmax(1)==vy
            if vl<best:
                best,selected=vl,e
                torch.save(net.state_dict(),ckpt.with_suffix(".tmp"))
                ckpt.with_suffix(".tmp").replace(ckpt)
            history.append(dict(epoch=e,seed=seed,seconds=elapsed+time.monotonic()-start,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,train_loss=total/weight,
                train_accuracy=correct/len(idx),val_loss=vl,val_accuracy=hits.float().mean().item(),
                val_occupied=hits[vy!=0].float().mean().item(),selected=selected))
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),lr=scheduler.state_dict(),rng=sampler.get_state(),
                            history=history,best=best,selected=selected),state.with_suffix(".tmp"))
            state.with_suffix(".tmp").replace(state)
            (OUT/f"{tag}.jsonl").write_text("".join(json.dumps(a)+"\n" for a in history))
            print(tag,e,round(history[-1]["val_occupied"],4),round(history[-1]["seconds"]),flush=True)
    (OUT/f"{tag}.done").touch()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("models",nargs="*",default=NEW)
    parser.add_argument("--seed",type=int,default=42)
    a=parser.parse_args()
    assert (OUT/"audit.json").exists()
    with ProcessPoolExecutor(3,max_tasks_per_child=1) as pool:
        jobs=[pool.submit(train,k,a.seed) for k in a.models]
        for job in jobs:job.result()
