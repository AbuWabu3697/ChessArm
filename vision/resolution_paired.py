"""Resample games with matched seeds held fixed, including paired camera checks."""
import numpy as np
from .resolution_eval import PRIMARY,OUT,source,truth,write
from .bias_metrics import read

def main():
    dst=OUT/"newLegal"
    trials=read(dst/"moves.csv")
    y=np.stack([truth(r) for _,r in source("newLegal")])
    raw=np.load(dst/"outputs.npz")
    pred=raw["probs"].argmax(-1)
    names=raw["names"].tolist()
    occ=y!=0
    nb=np.isin(y,[2,3,8,9])
    n=len(y)
    w=np.random.default_rng(44007).multinomial(n,np.full(n,1/n),5000)
    estimates={}
    for m in PRIMARY:
        tags=[m,m+"_43",m+"_44"]
        x=pred[:,[names.index(t) for t in tags]]
        hit=x==y[:,None]
        moves=np.array([[r["cause"]=="correct" for r in trials if r["model"]==t] for t in tags]).T
        swap=(np.isin(x,[2,8])&np.isin(y[:,None],[3,9]))|(np.isin(x,[3,9])&np.isin(y[:,None],[2,8]))
        for k,v,den in [("occupied",(hit&occ[:,None]).sum(2),occ.sum(1)),("perfect",hit.all(2),np.ones(n)),
                        ("moves",moves,np.ones(n)),("swaps",swap.sum(2),nb.sum(1))]:
            estimates[m,k]=v.sum(0)/den.sum(),(w@v.mean(1))/(w@den)
    rows=[]
    for (a,k),(ea,ba) in estimates.items():
        for b in PRIMARY:
            if a==b:continue
            eb,bb=estimates[b,k]
            lo,hi=np.percentile(ba-bb,[2.5,97.5])
            rows.append(dict(model=a,ref=b,metric=k,diff=(ea-eb).mean(),sd=(ea-eb).std(ddof=1),lo=lo,hi=hi,
                         relative=1-ea.mean()/eb.mean() if k=="swaps" else (ea-eb).mean()/(1-eb.mean())))
    write(OUT/"paired_seeds.csv",rows)
    hi=np.load(OUT/"camera896/outputs.npz")
    camera=[]
    for j,m in enumerate(hi["names"]):
        diff=((hi["probs"][:,j].argmax(-1)==y)*occ).astype(int)-((pred[:,names.index(m)]==y)*occ)
        lo,up=np.percentile((w@diff.sum(1))/(w@occ.sum(1)),[2.5,97.5])
        camera.append(dict(model=m,diff=diff.sum()/occ.sum(),lo=lo,hi=up))
    write(OUT/"camera.csv",camera)

if __name__=="__main__":main()
