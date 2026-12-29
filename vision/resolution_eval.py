"""Freeze validation choice before opening confirmation images for inference."""
from collections import Counter,defaultdict
import json,sys,time
import cv2,numpy as np,torch
from .resolution import BASE,NEW,OLD,OUT,CACHE,network,spec,crops
from .hybrid_eval import source as previous,VAL,REG,FINAL,truth,CL,SQUARES,offset,base_freq,write,assist,localize,predict,rows

PRIMARY=BASE+NEW
TEST=REG+FINAL+["newLegal","newSynthetic","camera896"]


def source(key):
    if key in TEST[-3:]:
        for r in rows(CACHE/key):
            yield CACHE/r["image"],r
    else:yield from previous(key)


def checkpoint(n):
    return (OLD if (OLD/f"{n}.pt").exists() else OUT)/f"{n}.pt"


def model(n):
    net=network(n)
    net.load_state_dict(torch.load(checkpoint(n),weights_only=True))
    return net.eval()


@torch.inference_mode()
def infer(key,names,dest):
    if key in TEST:assert (OUT/"selection.json").exists()
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/"outputs.npz").exists():
        assert np.load(dest/"outputs.npz")["names"].tolist()==names
        return
    nets={n:model(n) for n in names}
    old=OLD/key if key!="camera896" else OUT/"newLegal"
    saved=json.loads((old/"frames.json").read_text()) if (old/"frames.json").exists() else None
    detector=None if saved else localize.load()[0]
    frames,outputs,times=[],[],[]
    for i,(path,_) in enumerate(source(key)):
        rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        start=time.perf_counter()
        try:
            if saved:
                assert saved[i]["frame"]==path.stem
                if "reject" in saved[i]:raise localize.BoardUncertain(saved[i]["reject"])
                quad=np.float32(saved[i]["quad"])
                if key=="camera896":quad=(quad+.5)*2-.5
            else:quad,_=localize.refine(rgb,localize.corners(detector,rgb))
        except localize.BoardUncertain as e:
            frames.append(dict(frame=path.stem,reject=str(e)))
            outputs.append(np.full((len(names),64,13),np.nan,np.float32))
            times.append([np.nan]*(1+len(names)))
            continue
        pose=(time.perf_counter()-start)*1000 if not saved else 0.
        frames.append(dict(frame=path.stem,quad=quad.tolist()))
        batches={k:torch.from_numpy(crops(rgb,quad,*k)) for k in {spec(n)[:2] for n in names}}
        elapsed,probs={},{}
        for n in np.roll(names,i):
            start=time.perf_counter()
            probs[n]=predict(nets[n],batches[spec(n)[:2]],torch.arange(64)).softmax(1).numpy()
            elapsed[n]=(time.perf_counter()-start)*1000
        outputs.append([probs[n] for n in names])
        times.append([pose]+[elapsed[n] for n in names])
    (dest/"frames.json").write_text(json.dumps(frames))
    np.savez_compressed(dest/"tmp.npz",probs=outputs,timing=times,names=names)
    (dest/"tmp.npz").replace(dest/"outputs.npz")
    print(key,len(frames),flush=True)


def validate(names,folder):
    lookup=base_freq()
    stats=defaultdict(Counter)
    weights=json.loads((OLD/"selection.json").read_text())["weights"]
    for key in VAL:
        dest=folder/key
        infer(key,names,dest)
        outputs=np.load(dest/"outputs.npz")["probs"]
        for (_,r),frame in zip(source(key),outputs,strict=True):
            y=truth(r)
            occ=y>0
            rare=np.array([lookup[CL[c],s]<5 for c,s in zip(y,SQUARES)])&occ
            far=np.array([(offset(r,i)[2] or 0)>=10 for i in range(64)])
            for n,p in zip(names,frame):
                t=stats[n]
                ok=np.isfinite(p).all()
                hits=(p.argmax(1)==y)&ok
                def add(k,m):
                    t[k]+=hits[m].sum()
                    t[k+"_n"]+=m.sum()
                if key=="val":
                    add("rare",rare)
                    add("synthetic",occ)
                if key!="lowVal":
                    add("nb",np.isin(y,[2,3,8,9]))
                    add("far",far)
                else:add("low",occ)
                if key=="tune":
                    add("legal",occ)
                    t["perfect"]+=int(hits.all())
                    t["perfect_n"]+=1
                    t["moves_n"]+=1
                    if ok:
                        actual,s=assist(p,r)
                        t["moves"]+=int(s==actual)
    scores={n:{k:float(t[k]/t[k+"_n"]) for k in weights} for n,t in stats.items()}
    for t in scores.values():t["score"]=sum(t[k]*w for k,w in weights.items())
    write(folder/"validation.csv",[dict(model=n,**t) for n,t in scores.items()])
    return scores


def select():
    scores=validate(PRIMARY,OUT)
    pair=[max(c,key=lambda n:scores[n]["score"]) for c in (["R1","R3"],["R2","R4"])]
    (OUT/"shortlist.json").write_text(json.dumps(pair))
    print(pair)


def lock():
    import csv
    pair=json.loads((OUT/"shortlist.json").read_text())
    extra=sorted(p.stem for root in (OUT,OLD) for p in root.glob("*_4[34].done") if p.stem.split("_")[0] in PRIMARY)
    if extra:validate(extra,OUT/"repeat")
    rows0=list(csv.DictReader(open(OUT/"validation.csv")))
    if extra:rows0+=list(csv.DictReader(open(OUT/"repeat/validation.csv")))
    means={}
    for n in PRIMARY:
        subset=[r for r in rows0 if r["model"].split("_")[0]==n]
        means[n]={k:float(np.mean([float(r[k]) for r in subset])) for k in subset[0] if k!="model"}
        means[n]["sd"]=float(np.std([float(r["score"]) for r in subset]))
        means[n]["utility"]=means[n]["score"]-.5*means[n]["sd"]-.002*(spec(n)[0]==64)
    available=[n for n in PRIMARY if all(n+"_"+s in extra for s in ["43","44"])]
    a,b=[max([n for n in available if spec(n)[2]==xy],key=lambda n:means[n]["utility"]) for xy in (True,False)]
    choose=all(means[b][k]>=means[a][k]-d for k,d in dict(legal=.01,utility=.005,moves=.05,perfect=.05,rare=.03).items())
    with (OUT/"selection.json").open("x") as f:
        json.dump(dict(selected=b if choose else a,pair=[a,b],shortlist=pair,means=means,extra=extra),f,indent=2)


if __name__=="__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if sys.argv[1]=="select":select()
    elif sys.argv[1]=="lock":lock()
    else:
        extra=json.loads((OUT/"selection.json").read_text())["extra"]
        for key in sys.argv[2:] or TEST:
            infer(key,PRIMARY+(extra if key in ("newLegal","newSynthetic","finalLegal","finalSynthetic") else []),OUT/key)
