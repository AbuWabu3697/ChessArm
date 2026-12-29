"""Aggregate identical paired frames, keeping the d5 target distinct from its board."""
from collections import defaultdict
import csv,gzip,json
from pathlib import Path
import numpy as np
from .bias_audit import OUT,CL

NAMES="ABUCD"
SETS=("random","d5","low","synthetic","legal")
SQUARES=[f+str(r) for r in range(1,9) for f in "abcdefgh"]
BANDS=["0–2","2–5","5–8","8–10","10–12"]
REGIONS=["interior","edge","corner"]


def read(p):
    with (gzip.open(p,"rt") if p.suffix==".gz" else p.open()) as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def base_freq():
    return {(r["class"],r["square"]):int(r["count"]) for r in read(OUT/"displaced_distribution.csv")}


def diagnostic():
    # Every synthetic crop is tried at all 63 alternative inputs.
    reference=base_freq()
    stats=defaultdict(lambda:np.zeros(10))
    with gzip.open(OUT/"synthetic/substitutions.csv.gz","rt") as f:
        reader=csv.reader(f)
        next(reader)
        for n,frame,y,s,t,old,new,p,q,dt in reader:
            change=old!=new
            hit=old==y
            loss=hit and new!=y
            v=np.array([1,change,hit,loss,new==y and not hit,float(q)-float(p),abs(float(q)-float(p)),float(dt),
                        change and old.upper()=="N" and new.upper()=="P",change and old.upper()=="N" and new.upper()=="B"])
            for field,label in (("all","all"),("frequency","rare" if reference[y,s]<5 else "common"),
                                ("piece",y),("from_to",s+"-"+t),("substitute",t)):
                stats[n,field,label]+=v
    output=[]
    for (n,k,label),v in stats.items():
        total,flip,hit,lose,gain,diff,absolute,true_delta,npawn,nbishop=v
        output.append(dict(model=n,group=k,label=label,n=int(total),flip=flip/total,
                           correct_to_wrong=int(lose),wrong_to_correct=int(gain),loss_rate=lose/hit if hit else None,
                           delta=diff/total,abs_delta=absolute/total,true_delta=true_delta/total,
                           knight_to_pawn=int(npawn),knight_to_bishop=int(nbishop)))
    write(OUT/"sensitivity.csv",output)


def paired(key,data,ci):
    rng=np.random.default_rng(23200)
    for (measure,n),values in data.items():
        for ref in {"B":("A",),"C":("B","U"),"D":("B","C")}.get(n,()):
            arr=np.array(values,dtype=float)
            base=np.array(data[measure,ref],dtype=float)
            if not arr[:,1].sum():
                continue
            assert np.array_equal(arr[:,1],base[:,1])
            weights=arr[:,1]
            diff=arr[:,0]-base[:,0]
            idx=rng.integers(0,len(arr),(5000,len(arr)))
            den=weights[idx].sum(1)
            boots=diff[idx].sum(1)[den>0]/den[den>0]
            lo,hi=np.percentile(boots,[2.5,97.5])
            ci.append(dict(dataset=key,metric=measure,comparison=n+"-"+ref,delta=diff.sum()/weights.sum(),lo=lo,hi=hi))


def summarize():
    ref=base_freq()
    summaries,classes,categories,ci,matrices=[],[],[],[],[]
    for key in (*SETS,"probe"):
        frames=read(OUT/key/"frames.csv")
        rows=read(OUT/key/"predictions.csv.gz")
        units=defaultdict(list)
        values=defaultdict(list)
        for r in rows:
            units[r["frame"]].append(r)
        for n in NAMES:
            mat=np.zeros((13,13),int)
            binhits=color=correct_moves=wrong=full=occ=missed=assisted=0
            stats=defaultdict(lambda:[0,0])
            accepted=[f for f in frames if f["model"]==n]
            for f in accepted:
                rr=units[f["frame"]]
                if f["reject"]:
                    missed+=1
                if not f["reject"]:
                    assert len(rr)==(1 if key=="probe" else 64)
                scores=defaultdict(lambda:[0,0])
                for r in rr:
                    s,y,p=r["square"],r["true"],r[n]
                    i=SQUARES.index(s)
                    hit=int(y==p)
                    group=r[n+"_group"]
                    mat[CL.index(y),CL.index(p)]+=1
                    binhits+=int((group==".")==(y=="."))
                    color+=int(y!="." and group==("w" if y.isupper() else "b"))
                    fields=[("square_all",s),("combination",y+s)]
                    if y!=".":
                        region=REGIONS[int(i%8 in (0,7))+int(i//8 in (0,7))]
                        fields.extend([("square",s),("type",y.upper()),("region",region),
                                     ("frequency","rare" if ref[y,s]<5 else "common"),
                                     ("radius",BANDS[int(r["band"])]),("yaw",str(int(float(r["yaw"])//90)*90))])
                        for measure,keep in (("occupied",True),("knight",y.upper()=="N"),("bishop",y.upper()=="B"),
                                             ("far",float(r["radius"])>=8),("d5",s=="d5")):
                            if keep:
                                scores[measure][0]+=hit
                                scores[measure][1]+=1
                    for field in fields:
                        stats[field][0]+=hit
                        stats[field][1]+=1
                exact=int(bool(rr) and all(r["true"]==r[n] for r in rr))
                full+=exact
                scores["board"]=[exact,1]
                if f["move"]:
                    right=int(f["move"]==f["suggestion"])
                    correct_moves+=right
                    wrong+=int(not right and bool(f["suggestion"]))
                    assisted+=int(right and not exact)
                    scores["move"]=[right,1]
                for measure in ("occupied","knight","bishop","far","d5","board","move"):
                    values[measure,n].append(scores[measure])
            for (field,label),(hits,count) in stats.items():
                categories.append(dict(dataset=key,model=n,field=field,label=label,hits=hits,n=count,accuracy=hits/count))
            pr=mat.diagonal()/np.maximum(mat.sum(0),1)
            rec=mat.diagonal()/np.maximum(mat.sum(1),1)
            f1=2*pr*rec/np.maximum(1e-10,pr+rec)
            for i,c in enumerate(CL):
                classes.append(dict(dataset=key,model=n,label=c,count=mat[i].sum(),precision=pr[i],recall=rec[i],f1=f1[i]))
                matrices.append(dict(dataset=key,model=n,actual=c,**dict(zip(CL,mat[i]))))
            count=len(accepted)
            occ=mat[1:].sum()
            def confusion(a,b):
                return int(sum(mat[i,j] for i,y in enumerate(CL) for j,p in enumerate(CL) if y.upper()==a and p.upper()==b))
            times=np.array([[float(f["cnn_ms"]),float(f["pose_ms"])] for f in accepted if not f["reject"]])
            valid=mat.sum(1)>0
            summaries.append(dict(dataset=key,model=n,frames=count,rejects=missed,accuracy=mat.trace()/mat.sum(),
                occupied=mat.diagonal()[1:].sum()/occ,color=color/occ,binary=binhits/mat.sum(),
                macro_p=pr[valid].mean(),macro_r=rec[valid].mean(),macro_f1=f1[valid].mean(),
                perfect=full if key!="probe" else None,move=correct_moves if key not in ("synthetic","probe") else None,
                wrong=wrong,unresolved=count-correct_moves-wrong if key not in ("synthetic","probe") else None,
                helped=assisted,n_to_p=confusion("N","P"),n_to_b=confusion("N","B"),b_to_n=confusion("B","N"),
                cnn_ms=np.median(times[:,0]),total_ms=np.median(times.sum(1)),p95_ms=np.percentile(times.sum(1),95)))
        if key!="probe":
            paired(key,values,ci)
        values.clear()
    for name,data in zip(("summary","classes","groups","intervals","confusion"),(summaries,classes,categories,ci,matrices)):
        write(OUT/(name+".csv"),data)


if __name__=="__main__":
    summarize()
    diagnostic()
