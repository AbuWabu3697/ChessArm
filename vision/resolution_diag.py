"""Post-inference diagnostics. Simulator masks never enter classifier calls."""
from collections import Counter,defaultdict
import json,gzip,csv
import cv2,numpy as np,torch
from .resolution_eval import OUT,model,source,TEST,PRIMARY,truth,CL,SQUARES,offset,base_freq,write,predict
from .resolution import crops,upscale,spec,transform,extract,MATCH
from .bias_eval import counterfactual
from .bias_metrics import BANDS
from .bias_data import gen,init
@torch.inference_mode()
def diagnostics():
    torch.set_num_threads(2)
    root=OUT/"synthetic"
    loaded=np.load(root/"outputs.npz")
    names=loaded["names"].tolist()
    models={n:model(n) for n in ("H2","H3","R1","R3","I1")}
    ref=base_freq()
    probs=loaded["probs"]
    stats=defaultdict(list)
    for i,((path,r),frame) in enumerate(zip(source("synthetic"),json.loads((root/"frames.json").read_text()))):
        if "reject" in frame:continue
        rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        q=np.float32(frame["quad"])
        y=truth(r)
        idx=np.flatnonzero(y)
        for name,net in models.items():
            p=probs[i,names.index(name)]
            cf=counterfactual(net,crops(rgb,q,*spec(name)[:2]),p,idx)
            for k,alt in zip(idx,cf):
                alt=np.delete(alt,k,axis=0)
                pred=p[k].argmax()
                label=CL[y[k]]
                d=alt-p[k]
                v=np.array([(alt.argmax(1)!=pred).mean(),(alt.max(1)-p[k].max()).mean(),
                            abs(alt.max(1)-p[k].max()).mean(),d[:,y[k]].mean(),np.abs(d).sum(1).mean()/2,
                            ((pred==y[k])&(alt.argmax(1)!=y[k])).mean(),((pred!=y[k])&(alt.argmax(1)==y[k])).mean(),
                            *d.mean(0)])
                for group in ("all","rare" if ref[label,SQUARES[k]]<5 else "common",label,BANDS[offset(r,k)[3]]):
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

        for j,n in enumerate(names):
            p=probs[i,j,k]
            batch=torch.from_numpy(crops(rgb,np.float32(frame["quad"]),*spec(n)[:2])[k:k+1])
            fixed=models[n](batch,torch.tensor([27])).softmax(1)[0].numpy() if n in models else p
            rows.append(dict(model=n,square=SQUARES[k],piece=CL[t[k]],prediction=CL[p.argmax()],
                             fixed=CL[fixed.argmax()],confidence=p.max()))
    write(OUT/"relocation.csv",rows)
def geometry(path,quad,r,rgb):
    mask=cv2.imread(str(path.with_suffix(".png")),0)
    h=transform(quad,48)
    h[:2]+=8*h[2]
    y,x=np.nonzero(mask)
    xy=cv2.perspectiveTransform(np.float32(np.c_[x,y])[None],h)[0]
    rect=extract(cv2.warpPerspective(mask,h,(400,400),flags=cv2.INTER_NEAREST),64)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    for k,sub in enumerate(rect):
        target=xy[mask[y,x]==k+1]-[48*(k%8),48*(7-k//8)]
        clip=np.any((target<-.5)|(target>=63.5),axis=1).mean() if len(target) else 0
        obj=(mask==k+1).astype('uint8')
        ring=(cv2.dilate(obj,np.ones((5,5),np.uint8))>0)&(mask==0)
        contrast=abs(gray[ring].mean()-gray[obj>0].mean()) if ring.any() else 0
        yield dict(clip=clip,foreign=((sub>0)&(sub!=k+1)).mean(),contrast=contrast)


def errors(key):
    dest=OUT/key
    raw=np.load(dest/"outputs.npz")
    names=raw["names"].tolist()
    frames=json.loads((dest/"frames.json").read_text())
    counts=Counter()
    details=[]
    with gzip.open(dest/"errors.csv.gz","wt") as f:
        writer=None
        for i,((path,r),frame,p) in enumerate(zip(source(key),frames,raw["probs"],strict=True)):
            if "reject" in frame:continue
            y=truth(r)
            pred=p.argmax(-1)
            bad=pred!=y
            if key=="probe":bad[:,y==0]=False
            for a,b in MATCH.items():
                x,z=bad[names.index(b)],bad[names.index(a)]
                for mask,category in [(y>0,"occupied"),(np.isin(y,[2,3,8,9]),"NB"),(np.ones(64,bool),"all")]:
                    if key=="probe":mask&=y>0
                    for status,m in zip(["fixed","lost","both_wrong","both_correct"],[x&~z,~x&z,x&z,~x&~z]):
                        counts[a,b,category,status]+=int((mask&m).sum())
            q=np.float32(frame["quad"])
            rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            a,b=crops(rgb,q),crops(rgb,q,64)
            u=upscale(a)
            g=list(geometry(path,q,r,rgb)) if key in ("newLegal","newSynthetic") else None
            centers=cv2.perspectiveTransform(np.float32([[[k%8,7-k//8] for k in range(64)]]),np.linalg.inv(transform(q,1)))[0]
            for k,s in enumerate(SQUARES):
                x,y0=centers[k]
                neighbors=[t+CL[y[l]] for l,t in enumerate(SQUARES) if y[l] and max(abs(l%8-k%8),abs(l//8-k//8))==1]
                info=dict(frame=path.stem,square=s,label=CL[y[k]],cx=x,cy=y0,off_axis=np.hypot(x/rgb.shape[0]-.5,y0/rgb.shape[0]-.5),
                          neighbors=" ".join(neighbors),**dict(zip(["dx","dy","radius","band","yaw"],offset(r,k))))
                if g:
                    details.append(dict(info,**g[k],**{n:int(bad[j,k]) for j,n in enumerate(PRIMARY)}))
                if not bad[:,k].any():continue
                folder=dest/"crops"/path.stem
                folder.mkdir(exist_ok=True,parents=True)
                for t,img in zip(("H","I","R"),(a,u,b)):
                    assert cv2.imwrite(str(folder/f"{s}_{t}.png"),img[k,:,:,::-1])
                for j in np.flatnonzero(bad[:,k]):
                    row=dict(info,model=names[j],prediction=CL[pred[j,k]],confidence=p[j,k].max())
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
    if details:write(dest/"geometry.csv",details)
    write(dest/"transitions.csv",[dict(model=a,ref=b,subset=c,status=d,n=v) for (a,b,c,d),v in counts.items()])
    print(key,"errors saved",flush=True)


def hidden():
    init()
    dest=OUT/"newLegal"
    data={p.stem:r for p,r in source("newLegal")}
    rows=[]
    for row in csv.DictReader(open(dest/"geometry.csv")):
        if row["label"]=="." or not any(int(row[n]) for n in PRIMARY):continue
        s=row["square"]
        r=data[row["frame"]]
        visible=r["pieces"][s]["pixels"]
        alt=dict(r,omit_neighbors=[t[:2] for t in row["neighbors"].split()])
        gen.scene.render(alt)
        alone=alt["pieces"][s]["pixels"]
        rows.append(dict(row,hidden=max(0,1-visible/alone)))
    write(dest/"hidden.csv",rows)


if __name__=="__main__":
    cv2.setNumThreads(1)
    diagnostics()
    for key in TEST:errors(key)
    hidden()
