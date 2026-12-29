"""Independent scoring and post-hoc failure attribution for frozen RGB probabilities."""
import argparse,json
from collections import Counter,defaultdict
import numpy as np
import torch
import cv2
from .hybrid_eval import (OUT,CL,ALL,H,REG,FINAL,SQUARES,truth,model,source,offset,
                          assist,load_prior,interpret,tiles,counterfactual,write_failure,base_freq,write)
from .bias_metrics import BANDS,REGIONS,read


def ece(conf,hits):
    error=0.
    for i in range(10):
        mask=np.minimum((conf*10).astype(int),9)==i
        error+=abs((conf[mask]-hits[mask]).sum())
    return error/len(conf)


def classify_move(frame,r,prior,p,y):
    actual,suggestion=assist(p,r)
    src,dst=[SQUARES.index(actual[i:i+2]) for i in (0,2)]
    obs=interpret(p,prior)
    group=np.array(list(obs["occupancy"].values()))
    desired=np.array(["." if not i else "w" if i<=6 else "b" for i in y])
    bad=group!=desired
    stationary=np.array([y[i]==CL.index(piece.symbol() if (piece:=prior.piece_at(i)) else ".") for i in range(64)])
    exact=p.argmax(1)==y
    low=obs["occupancy_floor"]<.8
    nc=len(obs["candidates"])
    if suggestion:
        cause="correct" if actual==suggestion else "wrong"
    elif bad.any():
        cause="source" if bad[src] else "destination" if bad[dst] else "stationary" if (bad&stationary).any() else "other changed"
    elif nc>1:cause="ambiguous"
    elif not nc:cause="no legal match"
    elif low:cause="confidence"
    else:cause="other"
    return dict(frame,move=actual,suggestion=suggestion,cause=cause,perfect=int(exact.all()),candidates=nc,low=int(low),
                floor=obs["occupancy_floor"],src_exact=int(exact[src]),dst_exact=int(exact[dst]),
                src_group=int(not bad[src]),dst_group=int(not bad[dst]),
                stationary_labels=int((stationary&~exact).sum()),stationary_groups=int((stationary&bad).sum()),
                color_errors=int(((group!=".")&(desired!=".")&bad).sum()),
                mismatched=" ".join(SQUARES[i] for i in np.where(bad)[0]),
                below_threshold=" ".join(s for s,a in zip(SQUARES,p) if max(a[0],a[1:7].sum(),a[7:].sum())<.8))


def intervals(key,observations,names):
    rng=np.random.default_rng(34300)
    n=len(observations[names[0]])
    weights=rng.multinomial(n,np.full(n,1/n),5000).astype(float)
    metrics=["occupied","perfect","moves","rare","far","knight","bishop","d5"]
    estimates={}
    for name in names:
        a=np.array(observations[name],float)
        b=(weights@a.reshape(n,-1)).reshape(5000,-1,2)
        estimates[name]=(a.sum(0)[:,0]/np.maximum(a.sum(0)[:,1],1),b[:,:,0]/np.where(b[:,:,1]>0,b[:,:,1],np.nan))
    output=[]
    choice=json.loads((OUT/"selection.json").read_text())["selected"]
    for name in names:
        refs=["U","B",choice]
        if name in H[3:]:refs.append(H[H.index(name)-3])
        for ref in dict.fromkeys(refs):
            if name==ref:continue
            for j,metric in enumerate(metrics):
                draws=estimates[name][1][:,j]-estimates[ref][1][:,j]
                if np.isnan(draws).all():continue
                lo,hi=np.nanpercentile(draws,[2.5,97.5])
                output.append(dict(dataset=key,model=name,ref=ref,metric=metric,
                                   diff=estimates[name][0][j]-estimates[ref][0][j],lo=lo,hi=hi))
    return output


def score(key):
    out=OUT/key
    loaded=np.load(out/"outputs.npz")
    probs,times,names=loaded["probs"],loaded["timing"],loaded["names"].tolist()
    meta=json.loads((out/"frames.json").read_text())
    lookup=base_freq()
    summary,classes,groups,confusion,frames,moves,confidence=[],[],[],[],[],[],[]
    stats=defaultdict(Counter)
    values=defaultdict(list)
    data=list(source(key))
    assert len(data)==len(probs)
    assisted=key not in ("synthetic","finalSynthetic","probe")
    for j,n in enumerate(names):
        mat=np.zeros((13,13),int)
        pool=[]
        for i,(path,r) in enumerate(data):
            assert path.stem==meta[i]["frame"]
            y=truth(r)
            occ=y!=0
            frame=dict(dataset=key,model=n,frame=path.stem)
            p=probs[i,j]
            if not np.isfinite(p).all():
                frames.append(dict(frame,errors="",reject=meta[i]["reject"]))
                values[n].append([(0,0),(0,1),(0,int(assisted))]+[(0,0)]*5)
                continue
            pred=p.argmax(1)
            hits=pred==y
            group=np.stack((p[:,0],p[:,1:7].sum(1),p[:,7:].sum(1)),1)
            color=(y>0).astype(int)+(y>6)
            ghit=group.argmax(1)==color
            valid=occ if key=="probe" else np.ones(64,bool)
            np.add.at(mat,(y[valid],pred[valid]),1)
            pool.append(np.column_stack((hits,p.max(1),ghit,group.max(1),occ,(group.argmax(1)>0)==occ))[valid])
            frames.append(dict(frame,errors=int((~hits&valid).sum()),reject=""))
            correct=0
            if assisted:
                m=classify_move(frame,r,load_prior(r),p,y)
                moves.append(m)
                correct=int(m["cause"]=="correct")
            size=occ.sum()
            density="sparse" if size<=16 else "crowded" if size>=28 else "mid"
            rare=np.zeros(64,bool)
            far=np.zeros(64,bool)
            for k in np.flatnonzero(valid):
                s=SQUARES[k]
                label=CL[y[k]]
                fields=[("all_squares",s),("combination",label+s),("density_all",density)]
                if occ[k]:
                    _,_,rad,band,yaw=offset(r,k)
                    rare[k]=lookup[label,s]<5
                    far[k]=rad>=10
                    region=REGIONS[int(k%8 in (0,7))+int(k//8 in (0,7))]
                    fields+= [("square",s),("type",label.upper()),("density",density),("region",region),
                              ("band",BANDS[band]),("yaw",str(int(yaw//90)*90)),("exposure","rare" if rare[k] else "common")]
                    if rare[k]:fields.append(("rare_type",label.upper()))
                    if k//8 in (0,7) and occ[(k//8)*8:(k//8)*8+8].sum()>=6:fields.append(("back_rank","crowded"))
                    if key=="probe":fields.append(("probe_pred",label+CL[pred[k]]))
                for field in fields:
                    stats[n,field][int(hits[k])]+=1
            def score_mask(mask):
                return int((mask&hits).sum()),int(mask.sum())
            values[n].append([score_mask(occ),(int(hits.all()),1),(correct,int(assisted)),score_mask(rare),
                score_mask(far),score_mask(np.isin(y,[2,8])),score_mask(np.isin(y,[3,9])),(int(hits[35]),1)])
        a=np.concatenate(pool)
        ok=a[:,0].astype(bool)
        occ=a[:,4].astype(bool)
        for idx,kind in ((0,"label"),(2,"group")):
            for state in (0,1):
                subset=a[a[:,idx]==state,idx+1]
                if len(subset):
                    confidence.append(dict(model=n,kind=kind,correct=state,count=len(subset),mean=subset.mean(),
                        p05=np.percentile(subset,5),median=np.median(subset),p95=np.percentile(subset,95),high=(subset>=.9).sum()))
        pr=mat.diagonal()/np.maximum(mat.sum(0),1)
        re=mat.diagonal()/np.maximum(mat.sum(1),1)
        f1=2*pr*re/np.maximum(1e-12,pr+re)
        for k,c in enumerate(CL):
            classes.append(dict(model=n,label=c,n=mat[k].sum(),precision=pr[k],recall=re[k],f1=f1[k]))
            confusion.append(dict(model=n,actual=c,**dict(zip(CL,mat[k]))))
        for (name,(field,label)),counts in stats.items():
            if n==name:groups.append(dict(model=n,field=field,label=label,n=sum(counts.values()),accuracy=counts[1]/sum(counts.values())))
        per=[r for r in frames if r["model"]==n]
        mm=[r for r in moves if r["model"]==n]
        count=Counter(r["cause"] for r in mm)
        perfect=sum(r["errors"]==0 for r in per)
        failed=sum(bool(r["reject"]) for r in per)
        def conf(src,dst):return mat[np.ix_([src,src+6],[dst,dst+6])].sum()
        def avg(field):return np.mean([r[field] for r in mm]) if mm else None
        def group(field,label):
            h=stats[n,(field,label)]
            return h[1]/sum(h.values()) if h else None
        supported=mat.sum(1)>0
        total=times[:,0]+times[:,j+1]
        summary.append(dict(dataset=key,model=n,boards=len(per),rejected=failed,all=ok.mean(),occupied=ok[occ].mean(),
            binary=a[:,5].mean(),color=a[occ,2].mean(),macro_p=pr[supported].mean(),macro_r=re[supported].mean(),
            macro_f1=f1[supported].mean(),perfect=perfect if key!="probe" else None,errors=(~ok).sum()/(len(per)-failed),
            knight=group("type","N"),bishop=group("type","B"),rare=group("exposure","rare"),far=group("band","10–12"),
            d5=group("square","d5"),np=conf(2,1),nb=conf(2,3),bn=conf(3,2),ece=ece(a[:,1],ok),group_ece=ece(a[:,3],a[:,2]),
            moves=count["correct"] if assisted else None,wrong=count["wrong"],held=len(per)-count["correct"]-count["wrong"] if assisted else None,
            helped=sum(r["cause"]=="correct" and not r["perfect"] for r in mm),
            src_label=avg("src_exact"),dst_label=avg("dst_exact"),src_group=avg("src_group"),dst_group=avg("dst_group"),
            cnn_ms=np.nanmedian(times[:,j+1]),median_ms=np.nanmedian(total),p95_ms=np.nanpercentile(total,95)))
    for file,rows in dict(summary=summary,classes=classes,groups=groups,confusion=confusion,frames=frames,moves=moves,confidence=confidence).items():
        if rows:write(out/(file+".csv"),rows)
    if key!="probe":write(out/"intervals.csv",intervals(key,values,names))
    print(key,"scored",flush=True)


@torch.inference_mode()
def diagnostics():
    torch.set_num_threads(2)
    root=OUT/"synthetic"
    loaded=np.load(root/"outputs.npz")
    names=loaded["names"].tolist()
    models={n:model(n) for n in ("A","B","U","C","H1","H2","H3")}
    ref=base_freq()
    probs=loaded["probs"]
    stats=defaultdict(list)
    for i,((path,r),frame) in enumerate(zip(source("synthetic"),json.loads((root/"frames.json").read_text()))):
        if "reject" in frame:continue
        rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        crops=tiles(rgb,np.float32(frame["quad"]))
        y=truth(r)
        idx=np.flatnonzero(y)
        for name,net in models.items():
            p=probs[i,names.index(name)]
            cf=counterfactual(net,crops,p,idx)
            for k,alt in zip(idx,cf):
                alt=np.delete(alt,k,axis=0)
                pred=p[k].argmax()
                label=CL[y[k]]
                d=alt-p[k]
                v=np.array([(alt.argmax(1)!=pred).mean(),(alt.max(1)-p[k].max()).mean(),
                            abs(alt.max(1)-p[k].max()).mean(),d[:,y[k]].mean(),np.abs(d).sum(1).mean()/2,
                            ((pred==y[k])&(alt.argmax(1)!=y[k])).mean(),((pred!=y[k])&(alt.argmax(1)==y[k])).mean(),
                            *d.mean(0)])
                for group in ("all","rare" if ref[label,SQUARES[k]]<5 else "common",label):
                    stats[name,group].append(v)
    columns=["flip","top_delta","abs_top_delta","truth_delta","total_variation","broken","fixed",*["change_"+c for c in CL]]
    write(OUT/"sensitivity.csv",[dict(model=n,group=g,substitutions=63*len(a),**dict(zip(columns,np.mean(a,axis=0))))
                               for (n,g),a in stats.items()])
    root=OUT/"probe"
    loaded=np.load(root/"outputs.npz")
    probs=loaded["probs"]
    info=json.loads((root/"frames.json").read_text())
    # For coordinate-enabled networks use the same central xy for every physical location.
    rows=[]
    for i,((path,r),frame) in enumerate(zip(source("probe"),info)):
        if "reject" in frame:continue
        rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        t=truth(r)
        k=np.argmax(t)
        batch=torch.from_numpy(tiles(rgb,np.float32(frame["quad"]))[k:k+1])
        for j,n in enumerate(names):
            p=probs[i,j,k]
            fixed=models[n](batch,torch.tensor([27])).softmax(1)[0].numpy() if n in models else p
            rows.append(dict(model=n,square=SQUARES[k],piece=CL[t[k]],prediction=CL[p.argmax()],
                             fixed=CL[fixed.argmax()],confidence=p.max()))
    write(OUT/"relocation.csv",rows)


def examples():
    n=json.loads((OUT/"selection.json").read_text())["selected"]
    examples=[]
    for key in ("finalLegal","finalSynthetic","d5"):
        folder=OUT/key
        info=json.loads((folder/"frames.json").read_text())
        data=np.load(folder/"outputs.npz")
        names=data["names"].tolist()
        j=names.index(n)
        used=set()
        for i,(path,r) in enumerate(source(key)):
            if "reject" in info[i]:continue
            y=truth(r)
            p=data["probs"][i]
            for k in np.flatnonzero(p[j].argmax(1)!=y):
                c=CL[y[k]].upper()
                if c not in "NBRP" or c in used:continue
                dx,dy,rad,band,yaw=offset(r,k)
                if key!="d5" and rad<10:continue
                img=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
                q=np.float32(info[i]["quad"])
                tag=key+"_"+path.stem+"_"+SQUARES[k]
                write_failure(OUT/"examples"/tag,img,q,tiles(img,q)[k])
                examples.append(dict(tag=tag,piece=CL[y[k]],pred=CL[p[j,k].argmax()],confidence=p[j,k].max(),
                                     dx=dx,dy=dy,yaw=yaw,agree=sum(a[k].argmax()==p[j,k].argmax() for a in p[:11])))
                used.add(c)
    write(OUT/"examples.csv",examples)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["regression","final"])
    phase=parser.parse_args().phase
    for k in REG if phase=="regression" else FINAL:score(k)
    if phase=="regression":diagnostics()
    else:examples()
