"""All model inputs are image crops with (optionally) their own square indices."""
import csv,gzip,json,math
from pathlib import Path
from time import perf_counter
import chess
import cv2
import numpy as np
import torch
from .bias_audit import CL,ROOT,OUT
from .bias_train import VisualOnly,PieceCNN
from . import localize
from .recognition import tiles
from .scan import interpret
from .generate_dataset import square_xy
from .displaced_data import BINS
from .squares import transform

NAMES="ABUCD"
SETS=("random","d5","low","synthetic","legal")
SQUARES=chess.SQUARE_NAMES


def load_models():
    detector,_=localize.load()
    models={}
    for name in NAMES:
        path={"A":Path("results/displacement/baseline.pt"),"B":Path("results/displacement/candidate.pt")}.get(name,OUT/f"{name}.pt")
        model=VisualOnly() if name=="D" else PieceCNN()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        models[name]=model.eval()
    return detector,models


def records(key):
    root={"random":ROOT.parent/"displaced","low":ROOT.parent/"boards"}.get(key,ROOT)
    folder=root/"d5" if key=="d5" else root
    split="test" if root!=ROOT else key
    for r in map(json.loads,open(folder/"labels.jsonl")):
        if r["split"]==split:
            yield root/r["image"],r


def assist(probs,r):
    if not r["moves"]:
        return "",""
    b=chess.Board(r.get("before",chess.STARTING_FEN))
    for uci in r["moves"][:-1]:
        b.push_uci(uci)
    actual=r["moves"][-1]
    assert b.is_legal(chess.Move.from_uci(actual))
    result=interpret(probs,b)
    uci=result["suggestion"]
    # Same four-choice queen exception as autonomous.observe.
    if not uci and len(result["candidates"])==4:
        moves=[b.parse_uci(m) for m in result["candidates"]]
        if all(m.promotion for m in moves):
            queen=next(m for m in moves if m.promotion==chess.QUEEN)
            sq=chess.square_name(queen.to_square)
            if result["pieces"][sq]==("Q" if b.turn else "q") and result["confidence"][sq]>=.8 and result["occupancy_floor"]>=.8:
                uci=queen.uci()
    return actual,uci or ""


def offset(r,i):
    s=SQUARES[i]
    if s not in r["pieces"]:
        return [""]*5
    if "offset_mm" in r:
        x,y=r["offset_mm"].get(s,[0,0])
    else:
        y,negx=(np.array(r["pieces"][s]["xyz"][:2])-square_xy(i))*1000
        x=-negx
    rad=math.hypot(x,y)
    return [x,y,rad,int(np.searchsorted(BINS[1:-1],rad,side="right")),math.degrees(r["pieces"][s]["yaw_offset_rad"])%360]


def counterfactual(net,crops,probs,indices):
    # Compute shared convolution features once. Substitute all 64 coordinate pairs.
    batch=torch.from_numpy(crops[indices])
    f=net.features((batch.float().permute(0,3,1,2)-128)/64)
    joined=torch.cat((f[:,None].expand(-1,64,-1),net.xy.expand(len(f),-1,-1)),2)
    p=net.head(joined).softmax(-1).numpy()
    assert np.allclose(p[np.arange(len(f)),indices],probs[indices],atol=.0001)
    return p


def write_failure(folder,rgb,quad,crop):
    folder.mkdir(parents=True,exist_ok=True)
    h=transform(quad,24)
    h[:2]+=4*h[2]
    for name,img in (("camera",rgb),("board",cv2.warpPerspective(rgb,h,(200,200))),("crop",crop)):
        if not cv2.imwrite(str(folder/f"{name}.png"),img[:,:,::-1]):
            raise IOError(folder)


@torch.inference_mode()
def evaluate(key,detector,models):
    out=OUT/key
    out.mkdir(exist_ok=False)
    examples=set()
    with (out/"frames.csv").open("w") as a,gzip.open(out/"predictions.csv.gz","wt") as b,gzip.open(out/"substitutions.csv.gz","wt") as c:
        frames,rows,subs=map(csv.writer,(a,b,c))
        frames.writerow("frame model pose_ms cnn_ms move suggestion reject".split())
        rows.writerow("frame square true dx dy radius band yaw".split()+[n+t for n in NAMES for t in ("","_conf","_group")])
        subs.writerow("model frame true square substitute initial pred confidence new_confidence true_delta".split())
        for j,(path,r) in enumerate(records(key)):
            rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            start=perf_counter()
            try:
                quad,_=localize.refine(rgb,localize.corners(detector,rgb))
            except localize.BoardUncertain as e:
                for n in NAMES:
                    frames.writerow([path.stem,n,"","",r["moves"][-1] if r["moves"] else "","",str(e)])
                continue
            pose=(perf_counter()-start)*1000
            outputs={}
            for n in NAMES[j%5:]+NAMES[:j%5]:
                start=perf_counter()
                p=localize.classify(models[n],rgb,quad)
                outputs[n]=(p,(perf_counter()-start)*1000)
            # Labels and previous positions enter scoring only after inference.
            truth=[r["pieces"].get(s,{}).get("symbol",".") for s in SQUARES]
            crops=tiles(rgb,quad)
            preds=[]
            for n in NAMES:
                p,t=outputs[n]
                move,suggestion=assist(p,r)
                frames.writerow([path.stem,n,pose,t,move,suggestion,""])
                groups=list(interpret(p)["occupancy"].values())
                pred=[CL[i] for i in p.argmax(1)]
                preds.extend([pred,p.max(1),groups])
                if key=="synthetic" and n!="D":
                    idx=np.flatnonzero(np.array(truth)!=".")
                    cf=counterfactual(models[n],crops,p,idx)
                    for i,all_p in zip(idx,cf):
                        label=CL.index(truth[i])
                        for k,(guess,score,delta) in enumerate(zip(all_p.argmax(1),all_p.max(1),all_p[:,label]-p[i,label])):
                            if k!=i:
                                subs.writerow([n,path.stem,truth[i],SQUARES[i],SQUARES[k],pred[i],CL[guess],p[i].max(),score,delta])
            for i,s in enumerate(SQUARES):
                label=truth[i]
                if key=="probe" and label==".":
                    continue
                meta=offset(r,i)
                rows.writerow([path.stem,s,label,*meta,*[v[i] for v in preds]])
                for h,n in enumerate(NAMES):
                    tag=(n,label.upper())
                    if (key in ("random","d5") and label.upper() in ("N","B","R") and tag not in examples
                        and (s=="d5" if key=="d5" else meta[2]>=8) and preds[h*3][i]!=label):
                        examples.add(tag)
                        write_failure(out/f"{n}_{path.stem}_{s}",rgb,quad,crops[i])
    print(key,"complete",flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    detector,models=load_models()
    rgb=cv2.cvtColor(cv2.imread(str(next(records("random"))[0])),cv2.COLOR_BGR2RGB)
    for model in models.values():
        localize.recognize((detector,model),rgb)
    for key in (*SETS,"probe"):
        evaluate(key,detector,models)
