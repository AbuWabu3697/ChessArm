"""Independent scoring and post-hoc failure attribution for frozen RGB probabilities."""
import argparse,json
from collections import Counter,defaultdict
import numpy as np
import torch
import cv2
from .hybrid_eval import CL,SQUARES,truth,offset,assist,load_prior,interpret,base_freq,write
from .resolution_eval import OUT,source,TEST,PRIMARY
from .hybrid_metrics import classify_move,ece
from .bias_metrics import BANDS,REGIONS,read

def intervals(key,observations,names):
    rng=np.random.default_rng(34300)
    n=len(observations[names[0]])
    weights=rng.multinomial(n,np.full(n,1/n),5000).astype(float)
    metrics=["occupied","perfect","moves","rare","far","knight","bishop","d5","swaps","all"]
    estimates={}
    for name in names:
        a=np.array(observations[name],float)
        b=(weights@a.reshape(n,-1)).reshape(5000,-1,2)
        estimates[name]=(a.sum(0)[:,0]/np.maximum(a.sum(0)[:,1],1),b[:,:,0]/np.where(b[:,:,1]>0,b[:,:,1],np.nan))
    output=[]
    choice=json.loads((OUT/"selection.json").read_text())["selected"]
    for name in names:
        refs=[n for n in names if n.partition("_")[2]==name.partition("_")[2]]

        for ref in dict.fromkeys(refs):
            if name==ref:continue
            for j,metric in enumerate(metrics):
                draws=estimates[name][1][:,j]-estimates[ref][1][:,j]
                if np.isnan(draws).all():continue
                lo,hi=np.nanpercentile(draws,[2.5,97.5])
                output.append(dict(dataset=key,model=name,ref=ref,metric=metric,
                                   relative=(estimates[name][0][j]-estimates[ref][0][j])/max(1e-12,1-estimates[ref][0][j]) if metric!="swaps" else 1-estimates[name][0][j]/max(1e-12,estimates[ref][0][j]),diff=estimates[name][0][j]-estimates[ref][0][j],lo=lo,hi=hi))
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
    assisted=key not in ("synthetic","finalSynthetic","newSynthetic","probe")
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
                values[n].append([(0,0),(0,1),(0,int(assisted))]+[(0,0)]*7)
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
                    fields+= [("camera_row",s[1]),("square",s),("type",label.upper()),("density",density),("region",region),
                              ("band",BANDS[band]),("yaw",str(int(yaw//90)*90)),("exposure","rare" if rare[k] else "common")]
                    if rare[k]:fields.append(("rare_type",label.upper()))
                    if k//8 in (0,7) and occ[(k//8)*8:(k//8)*8+8].sum()>=6:fields.append(("back_rank","crowded"))
                    if key=="probe":fields.append(("probe_pred",label+CL[pred[k]]))
                for field in fields:
                    stats[n,field][int(hits[k])]+=1
            def score_mask(mask):
                return int((mask&hits).sum()),int(mask.sum())
            values[n].append([score_mask(occ),(int(hits.all()),1),(correct,int(assisted)),score_mask(rare),
                score_mask(far),score_mask(np.isin(y,[2,8])),score_mask(np.isin(y,[3,9])),(int(hits[35]),1),
                (int(((np.isin(y,[2,8])&np.isin(pred,[3,9]))|(np.isin(y,[3,9])&np.isin(pred,[2,8]))).sum()),int(np.isin(y,[2,3,8,9]).sum())),
                (int(hits.sum()),64)])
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
            cnn_ms=np.nanmedian(times[:,j+1]),cached_path_median_ms=np.nanmedian(total),cached_path_p95_ms=np.nanpercentile(total,95)))
    for file,rows in dict(summary=summary,classes=classes,groups=groups,confusion=confusion,frames=frames,moves=moves,confidence=confidence).items():
        if rows:write(out/(file+".csv"),rows)
    if key!="probe":write(out/"intervals.csv",intervals(key,values,names))
    print(key,"scored",flush=True)



if __name__=="__main__":
    import sys
    for key in sys.argv[1:] or TEST:score(key)
