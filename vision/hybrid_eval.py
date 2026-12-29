"""Image-only paired inference, followed by separate validation and chess analysis."""
import argparse,json
from collections import defaultdict,Counter
from time import perf_counter
from pathlib import Path
import cv2,chess
import numpy as np
import torch
from .bias_eval import records,offset,counterfactual,write_failure,CL,SQUARES,assist
from .bias_metrics import read,write,base_freq
from .hybrid_data import DATA,ROOT,OUT,rows
from .hybrid_train import Pixels,PieceCNN,VisualOnly,predict
from . import localize
from .recognition import tiles
from .scan import interpret

H=[f"H{i}" for i in range(1,7)]
ALL=list("ABUCD")+H
REG=["random","legal","low","d5","synthetic","probe"]
FINAL=["finalLegal","finalSynthetic"]
VAL=["tune","val","lowVal"]


def source(key):
    if key in REG:
        yield from records(key)
    elif key in VAL+FINAL:
        d=DATA/"boards" if key=="lowVal" else DATA/"bias" if key=="val" else ROOT/key
        for r in rows(d):
            if r["split"]==("val" if key=="lowVal" else key):
                yield (ROOT if d.parent==ROOT else d)/r["image"],r


def model(name):
    paths={"A":"displacement/baseline","B":"displacement/candidate",
           **{n:f"bias/{n}" for n in "UCD"}}
    net=Pixels() if name.split("_")[0] in ["D",*H[3:]] else PieceCNN()
    path=Path("results")/(paths.get(name,"hybrid/"+name)+".pt")
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return net.eval()


def load_prior(r):
    if not r["moves"]:return None
    b=chess.Board(r.get("before",chess.STARTING_FEN))
    for m in r["moves"][:-1]:b.push_uci(m)
    return b


@torch.inference_mode()
def infer(key,names,dest):
    cv2.setNumThreads(1)
    detector,_=localize.load()
    nets={n:model(n) for n in names}
    dest.mkdir(exist_ok=False)
    frames,posteriors,timing=[],[],[]
    for j,(path,r) in enumerate(source(key)):
        rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        if j==0:
            for _ in range(3):
                p,_=localize.refine(rgb,localize.corners(detector,rgb))
                for net in nets.values():
                    predict(net,torch.from_numpy(tiles(rgb,p)),torch.arange(64))
        start=perf_counter()
        try:
            quad,_=localize.refine(rgb,localize.corners(detector,rgb))
        except localize.BoardUncertain as e:
            frames.append(dict(frame=path.stem,reject=str(e)))
            posteriors.append(np.full((len(names),64,13),np.nan,np.float32))
            timing.append([np.nan]*(1+len(names)))
            continue
        pose=(perf_counter()-start)*1000
        results={}
        for n in np.roll(names,j):
            start=perf_counter()
            batch=torch.from_numpy(tiles(rgb,quad))
            probs=predict(nets[n],batch,torch.arange(64)).softmax(1).numpy()
            results[n]=probs,(perf_counter()-start)*1000
        posteriors.append([results[n][0] for n in names])
        timing.append([pose]+[results[n][1] for n in names])
        frames.append(dict(frame=path.stem,quad=quad.tolist()))
    np.savez_compressed(dest/"outputs.npz",probs=posteriors,timing=timing,names=names)
    (dest/"frames.json").write_text(json.dumps(frames))
    print(key,len(frames),"rejected",sum("reject" in f for f in frames),flush=True)


def truth(r):
    return np.array([CL.index(r["pieces"].get(s,{}).get("symbol",".")) for s in SQUARES])


def validate():
    reference=base_freq()
    scores=defaultdict(Counter)
    sweeps=defaultdict(Counter)
    for key in VAL:
        dest=OUT/key
        infer(key,ALL,dest)
        outputs=np.load(dest/"outputs.npz")["probs"]
        for (_,r),frame in zip(source(key),outputs):
            y=truth(r)
            occ=y>0
            rare=np.array([reference[CL[c],s]<5 for c,s in zip(y,SQUARES)]) & occ
            far=np.array([(offset(r,i)[2] or 0)>=10 for i in range(64)])
            for n,p in zip(ALL,frame):
                t=scores[n]
                ok=np.isfinite(p).all()
                hits=(p.argmax(1)==y)&ok
                def add(label,mask):
                    t[label]+=int(hits[mask].sum())
                    t[label+"_n"]+=int(mask.sum())
                if key=="val":
                    add("rare",rare)
                    add("synthetic",occ)
                if key in ("val","tune"):
                    add("nb",np.isin(y,[2,3,8,9]))
                    add("far",far)
                if key=="lowVal":add("low",occ)
                if key=="tune":
                    add("legal",occ)
                    t["perfect"]+=int(hits.all())
                    t["perfect_n"]+=1
                    t["moves_n"]+=1
                    if not ok:continue
                    actual,s=assist(p,r)
                    t["moves"]+=int(s==actual)
                    result=interpret(p,load_prior(r))
                    cand=result["candidates"]
                    for threshold in (.5,.6,.7,.75,.8,.85,.9,.95):
                        # Mirror promotion exception for each trial threshold.
                        alt=cand[0] if len(cand)==1 else ""
                        if len(cand)==4 and all(len(m)==5 for m in cand):
                            q=next(m for m in cand if m.endswith("q"))
                            sq=q[2:4]
                            if result["pieces"][sq]==("Q" if load_prior(r).turn else "q") and result["confidence"][sq]>=threshold:
                                alt=q
                        if result["occupancy_floor"]<threshold:alt=""
                        if threshold==.8:assert alt==s
                        sweeps[n,threshold]["correct" if alt==actual else "wrong" if alt else "held"]+=1
    weights=dict(legal=.25,synthetic=.10,rare=.15,nb=.10,far=.10,low=.10,perfect=.10,moves=.10)
    metrics={n:{l:t[l]/t[l+"_n"] for l in weights} for n,t in scores.items()}
    for v in metrics.values():v["score"]=sum(v[k]*w for k,w in weights.items())
    pair=max(range(3),key=lambda i:metrics[H[i]]["score"]+metrics[H[i+3]]["score"])
    xy,visual=H[pair],H[pair+3]
    a,b=metrics[xy],metrics[visual]
    choose=all(b[k]>=a[k]-margin for k,margin in dict(legal=.01,score=.005,moves=.05,perfect=.05,rare=.03).items())
    selected=visual if choose else xy
    write(OUT/"validation.csv",[dict(model=n,**v) for n,v in metrics.items()])
    write(OUT/"thresholds.csv",[dict(model=n,threshold=q,correct=r["correct"],wrong=r["wrong"],held=r["held"]) for (n,q),r in sweeps.items()])
    (OUT/"selection.json").write_text(json.dumps(dict(weights=weights,selected=selected,pair=[xy,visual]),indent=2))
    print(selected,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["validate","regression","final"])
    phase=p.parse_args().phase
    if phase=="validate":validate()
    else:
        choice=json.loads((OUT/"selection.json").read_text())
        names=ALL.copy()
        if phase=="final":
            names.extend(choice["selected"]+"_"+str(s) for s in (43,44))
        for key in (REG if phase=="regression" else FINAL):
            infer(key,names,OUT/key)
