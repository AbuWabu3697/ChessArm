"""Build the self-contained study page and paired diagnostic panels."""
import json,csv,base64,statistics
from collections import Counter
import numpy as np,cv2,torch
from .resolution_eval import PRIMARY,TEST,OUT,OLD,CL,SQUARES,model,predict
from .resolution import MATCH,spec
from .bias_report import table,chart,heat,pct
from .bias_metrics import BANDS,read,write

order="H2 I1 R1 H5 R2 H3 R3 H6 I2 R4".split()
pairs="R1-H2 R2-H5 R3-H3 R4-H6 R2-R1 R4-R3 R3-R1 R4-R2 R1-I1 R4-I2 I1-H2 I2-H6".split()


def val(r,k):
    if k in ("perfect","moves"):return int(r[k])/int(r["boards"])
    return float(r[k])


def swaps(r):return int(r["nb"])+int(r["bn"])


def image(a):
    return '<img width="112" src="data:image/png;base64,'+base64.b64encode(cv2.imencode(".png",a)[1]).decode()+'">'


@torch.inference_mode()
def examples(data):
    torch.set_num_threads(2)
    root=OUT/"newLegal"
    results=[]
    raw=np.load(root/"outputs.npz")
    probs=raw["probs"]
    net=model("R1")
    for h,r,status in [(1,0,"Recovered"),(0,1,"Lost"),(1,1,"Persistent")]:
        for piece in ("N","B"):
            subset=[a for a in data if a["H2"]==str(h) and a["R1"]==str(r) and a["label"].upper()==piece]
            if not subset:continue
            a=min(subset,key=lambda row:float(row["clip"]))
            frame,s=a["frame"],a["square"]
            k=SQUARES.index(s)
            j=int(frame)
            c=CL.index(a["label"])
            imgs=[]
            for suffix,n in zip("HIR",("H2","I1","R1")):
                im=cv2.imread(str(root/"crops"/frame/f"{s}_{suffix}.png"))
                p=probs[j,PRIMARY.index(n),k]
                imgs.append(f'<div>{image(im)}<br>{n} · {CL[p.argmax()]} {p.max():.1%}</div>')
            batch=np.repeat(im[None,:,:,::-1],65,axis=0)
            for m in range(64):
                y,x=8*(m//8),8*(m%8)
                batch[m+1,y:y+8,x:x+8]=128
            score=predict(net,torch.from_numpy(batch.copy()),torch.full((65,),k)).softmax(1)[:,c].numpy()
            diff=(score[0]-score[1:]).reshape(8,8)
            sensitivity=np.uint8(np.clip(diff/max(.01,diff.max()),0,1)*255)
            overlay=cv2.addWeighted(im,.55,cv2.applyColorMap(cv2.resize(sensitivity,(64,64),interpolation=cv2.INTER_NEAREST),cv2.COLORMAP_INFERNO),.45,0)
            results.append(f'<article><b>{status} · {frame} / {s} · true {a["label"]}</b><div class="flex">{"".join(imgs)}<div>{image(overlay)}<br>Δ max {diff.max():.3f}</div></div>{float(a["radius"]):.1f} mm · yaw {float(a["yaw"]):.0f}° · clipped {pct(a["clip"])} · neighbors {a["neighbors"] or "none"}</article>')
    return "".join(results)


def report():
    sel=json.loads((OUT/"selection.json").read_text())
    pick=sel["selected"]
    sets={k:{a["model"]:a for a in read(OUT/k/"summary.csv")} for k in TEST}
    legal,synth,prior=[sets[k] for k in ("newLegal","newSynthetic","finalLegal")]
    intervals={(a["model"],a["ref"],a["metric"]):a for a in read(OUT/"newLegal/intervals.csv")}
    def ci(n,m,k="occupied"):
        x=intervals[n,m,k]
        return f'{100*float(x["diff"]):+.2f} [{100*float(x["lo"]):+.2f}, {100*float(x["hi"]):+.2f}]'
    sections=[]
    def add(title,body):sections.append(f'<section><h2>{title}</h2>{body}</section>')
    def summary(k,sk):
        rows=[]
        for n in order:
            a,b=sets[k][n],sets[sk][n]
            size,up,xy,p=spec(n)
            rows.append([n,"32→64" if up else size,"50/50" if p==2 else "25/75","yes" if xy else "no",
                *[pct(val(a,x)) for x in ("occupied","all","perfect","knight","bishop")],swaps(a),
                *[pct(val(a,x)) for x in ("far","moves")],pct(b["occupied"]),pct(b["rare"])])
        return table(["ID","Input","Mix","XY","Occupied","All","Board","Knight","Bishop","Swaps","10–12","Moves","Synthetic","Rare"],rows)
    add("01 / Independent confirmation",'<p>200 new legal games and 320 balanced boards. The primary outcome is exact identity on occupied legal squares. Each board has one move trial. Mix lists natural then balanced. Tables without seed suffixes use seed 42. Uppercase denotes white.</p>'+summary("newLegal","newSynthetic"))
    add("02 / Matched comparisons",'<p>Percentage-point differences with 95% paired percentile intervals. Positive favors the first model except for swaps, where lower is better. The last column gives relative occupied error reduction. Each of 5,000 draws resamples boards or single move trials as units. These pointwise intervals condition on one seed and do not adjust for multiple comparisons.</p>'+table(["Contrast","Occupied","Board","Swap rate","Moves","Extreme","Error reduction"],[[pair,*[ci(*pair.split("-"),k) for k in ("occupied","perfect","swaps","moves","far")],pct(intervals[(*pair.split("-"),"occupied")]["relative"])] for pair in pairs]))
    seedrows=[]
    for n in order:
        ns=[m for m in legal if m.split("_")[0]==n]
        for k in ("occupied","perfect","moves","far","synthetic","rare"):
            v=[val(synth[m],"occupied" if k=="synthetic" else k) if k in ("synthetic","rare") else val(legal[m],k) for m in ns]
            seedrows.append(dict(model=n,metric=k,count=len(ns),mean=np.mean(v),sd=np.std(v,ddof=1) if len(v)>1 else ""))
    write(OUT/"seeds.csv",seedrows)
    def agg(n,k):
        r=next(r for r in seedrows if r["model"]==n and r["metric"]==k)
        return pct(r["mean"])+(f' ± {100*r["sd"]:.2f}' if r["count"]>1 else " *")
    add("03 / Training variability",'<p>Mean ± sample SD in points, seeds 42–44. An asterisk marks a single run. Board sampling uncertainty and training variability answer different questions.</p>'+table(["Model","Legal","Board","Moves","Extreme","Synthetic","Rare"],[[n,*[agg(n,k) for k in ("occupied","perfect","moves","far","synthetic","rare")]] for n in order]))
    v=sel["means"]
    add("04 / Validation decision",f'<p>The native shortlist was {" and ".join(sel["shortlist"])}. The validation rule chose <b>{pick}</b> before confirmation. The utility subtracts half the score SD and 0.2 points at 64 for compute. Among repeated candidates, the pixel-only model may trail by up to 1 point legal, 0.5 utility, 5 moves, 5 perfect and 3 rare. Formal non-inferiority requires the lower legal interval above −1 point. No deployment occurred.</p>'+table(["ID","Legal","Board","Rare","N/B","Moves","Score","Utility"],[[n,*[pct(v[n][k]) for k in ("legal","perfect","rare","nb","moves","score","utility")]] for n in order]))
    add("05 / Historical regression",summary("finalLegal","finalSynthetic")+ '<p>The first table replays Experiment 3. Below are occupied accuracies on earlier benchmarks. The d5 column scores d5 itself. Probe uses only the single occupied square. Camera 896 rerenders new legal scenes with matched poses, fixed scaled corners and no retraining.</p>'+table(["ID","Random 200","Legal 120","Low 100","d5 × 60","Balanced 320","Rare","Probe","Camera 896"],[[n,*[pct(sets[k][n]["d5" if k=="d5" else "occupied"]) for k in TEST[:5]],pct(sets["synthetic"][n]["rare"]),pct(sets["probe"][n]["occupied"]),pct(sets["camera896"][n]["occupied"])] for n in order]))
    groups={(r["model"],r["field"],r["label"]):float(r["accuracy"]) for r in read(OUT/"newLegal/groups.csv")}
    plots=""
    for field,labels,title in [("type",list("PNBRQK"),"Piece type"),("band",BANDS,"Radius · mm"),("yaw",["0","90","180","270"],"Yaw · 90° bins"),("camera_row",list("12345678"),"Rank")]:
        plots+=f'<h3>{title}</h3><div class="grid">'
        for names in [["H2","I1","R1","H5","R2"],["H3","R3","H6","I2","R4"]]:
            plots+=chart(labels,{n:[groups[n,field,l] for l in labels] for n in names})
        plots+="</div>"
    add("06 / Geometry and placement",plots+'<div class="grid">'+''.join(heat(n,{s:groups.get((n,"square",s)) for s in SQUARES}) for n in ["H2","R1","H6","R4"])+'</div><p>Numbers on the maps are occupied recall percentages. Square counts differ. Consult groups.csv for denominators.</p>')
    tr=read(OUT/"newLegal/transitions.csv")
    add("07 / When predictions change",table(["Model","Reference","Subset","Fixed","Lost","Both wrong","Both right"],[[n,b,c,*[next(t["n"] for t in tr if t["model"]==n and t["subset"]==c and t["status"]==d) for d in ("fixed","lost","both_wrong","both_correct")]] for n,b in MATCH.items() for c in ("occupied","NB")]))
    data=read(OUT/"newLegal/geometry.csv")
    hidden=read(OUT/"newLegal/hidden.csv")
    add("08 / Matched failures",'<p>Examples favor minimal clipping in each outcome group. Compare the knight profile and neck with the rounded bishop head. The last panel masks one 8 × 8 patch at a time with mid-gray. Brighter patches show larger drops in true-class probability relative to this image’s maximum. Perturbations can create artificial edges and cannot prove which feature a model learned.</p>'+examples(data))
    rows=[]
    for n in ["R1","R2","R3","R4"]:
        for kind in ["all errors","persistent"]:
            a=[r for r in hidden if int(r[n]) and (kind=="all errors" or int(r[MATCH[n]]))]
            flags=np.array([[float(r["clip"])>.05,float(r["hidden"])>.05,float(r["off_axis"])>.28,float(r["foreign"])>.10,float(r["contrast"])<25] for r in a])
            rows.append([n,kind,len(a),*[pct(x) for x in flags.mean(0)],pct((~flags.any(1)).mean())])
    add("09 / Limits of visible geometry",'<p>New legal occupied errors only. Flags overlap. Clipping means over 5% of visible target pixels fall outside the physical crop. Hidden means over 5% lost versus a matched rerender without immediate neighbors. Off-axis means center distance over 28% of frame width. Foreign means over 10% of the crop belongs to neighbors. Low contrast means under 25 gray levels between the target and its exterior background ring. Unflagged cases may include silhouette ambiguity, fine-detail loss or classifier limitations. No flag estimates a guaranteed repair rate.</p>'+table(["Model","Errors","Count","Clipped","Hidden","Off-axis","Foreign","Low contrast","Unflagged"],rows))
    sens=read(OUT/"sensitivity.csv")
    add("10 / Coordinate substitution",'<p>Each occupied synthetic image is held fixed under all 63 alternate square inputs. TV measures total variation in the 13 probabilities. Pixel-only networks have no coordinate buffer or square argument. Physical relocation can still change appearance and accuracy through lighting, perspective and background. See relocation.csv and the probe column.</p>'+table(["Model","Group","Changes","Mean |Δ confidence|","TV","Broken","Fixed"],[[a["model"],a["group"],*[pct(a[k]) for k in ("flip","abs_top_delta","total_variation","broken","fixed")]] for a in sens if a["group"] in ["all","rare","10–12"]]))
    moves=""
    for key in ("finalLegal","newLegal"):
        trials=read(OUT/key/"moves.csv")
        rows=[]
        for n in order:
            a=[r for r in trials if r["model"]==n]
            c=Counter(r["cause"] for r in a)
            rows.append([n,c["correct"],c["wrong"],sets[key][n]["held"],*[c[k] for k in ("source","destination","stationary","confidence","ambiguous")],sum(int(r["stationary_labels"]) for r in a),sum(int(r["candidates"])>1 for r in a)])
        moves+=f'<h3>{key}</h3>'+table(["Model","Correct","Wrong","Held","Source","Dest.","Stationary","Confidence","Ambiguous","Stationary labels","Multiple"],rows)
    add("11 / Move recognition",moves+'<p>The unchanged recognizer uses occupancy groups and legal moves after independent prediction. The first failure cause takes precedence. Stationary labels count all unchanged-square identity errors, including ones that do not block play. Multiple counts trials with more than one candidate. For zero wrong moves in 200 independent trials the one-sided 95% upper bound is 1.49% per trial. Do not pool models evaluated on the same games.</p>')
    add("12 / Calibration and confusion",table(["Model","Occupancy","Color","Macro F1","Errors/board","Label ECE","Group ECE","N→B","B→N","Swap rate"],[[n,pct(a["binary"]),pct(a["color"]),pct(a["macro_f1"]),f'{float(a["errors"]):.2f}',pct(a["ece"]),pct(a["group_ece"]),a["nb"],a["bn"],pct(swaps(a)/sum(int(r["n"]) for r in read(OUT/"newLegal/classes.csv") if r["model"]==n and r["label"] in "NnBb"))] for n in order for a in [legal[n]]])+"".join(f'<details><summary>{n} · true rows and predicted columns</summary>'+table(["True",*CL],[[a["actual"],*[a[c] for c in CL]] for a in read(OUT/"newLegal/confusion.csv") if a["model"]==n])+"</details>" for n in order))
    audit=json.loads((OUT/"audit.json").read_text())
    add("13 / From camera to classifier",f"""<p>448 × 448 RGB JPEG → area resize to 96 × 96 and divide by 255 for YOLO Pose → two bilinear 256 × 256 grayscale grid fits, subpixel refinement and RANSAC. The predicted corners drive one direct RGB homography per resolution. Pixel-center endpoints are −0.5 and 8 × side − 0.5 before padding. Bilinear interpolation, constant black outside the image. Training uses supplied corners, as in Experiment 3.</p>
    <p>Example training corners in source pixels, a8 clockwise: {audit["example"]}. Mean side length per cell across 5,320 source boards ranges from 28.09 to 36.37 pixels, median 31.93. Average shortest and longest cell per board are 31.63 and 32.31 pixels. Top and bottom rows both average about 31.97. Camera tilt varies, so a fixed rank is not always nearer.</p>
    <p>H uses a 200-pixel board with 192 playable, 24 per square and four extra pixels per side. R doubles each dimension from the camera image. I resizes H crops bilinearly. The simulated square is 31 mm with 5.17 mm of context on each side. R can retain information H loses, but 48 playable pixels exceed the source sampling density.</p>
    <p>RGB (x − 128)/64 → pixel unshuffle ×2 → five 3 × 3 convolutions with batch normalization and ReLU → average pool → flatten → 96 ReLU → 13 logits. Channels after unshuffle and convolutions are 12, 24, 32, 40, 64, 64. H spatial sides are 16, 16, 8, 8, 4, 4. R and I double them. Pooling by 2 or 4 retains 2 × 2 × 64 for all. XY models append normalized file and rank before the head. Final convolution receptive span is 42 pixels, 1.75 or 0.875 squares. Pooled nominal spans are 50 or 66 pixels including padding. The head sees the full crop. These theoretical spans do not describe actual influence for a particular input.</p>
    <p>H2/H5 and their counterparts use 38,400 natural and 38,400 balanced occupied crops. H3/H6 use 19,200 and 57,600. Every epoch adds the same 6,400 empty samples. AdamW, cosine 0.003 to 0.0002, 325 batches of 256 per epoch, maximum ten epochs and patience three. The best class-balanced validation loss sets the checkpoint. No changes to the scene, gameplay, detector, margins or silhouette search.</p>""")
    curves=""
    costs=[]
    for n in order+sel["extra"]:
        log=(OLD if n.startswith("H") and (OLD/f"{n}.jsonl").exists() else OUT)/f"{n}.jsonl"
        history=list(map(json.loads,log.read_text().splitlines()))
        last=history[-1]
        costs.append([n,len(history),last["selected"],round(last["seconds"]),round(last["peak_rss_bytes"]/2**20) if "peak_rss_bytes" in last else "—"])
        curves+=f'<details><summary>{n} · epoch {last["selected"]}</summary><div class="grid">'
        for keys in [["train_loss","val_loss"],["train_accuracy","val_accuracy","val_occupied"]]:
            series={k:[r[k] for r in history] for k in keys}
            curves+=chart(range(1,len(history)+1),series,max(1,max(map(max,series.values()))))
        curves+='</div></details>'
    add("14 / Learning curves",curves+table(["Model","Epochs","Best","Seconds","Peak MiB"],costs))
    hardware=json.loads((OUT/"hardware.json").read_text())
    bench=read(OUT/"bench.csv")
    add("15 / Runtime",f'<p>{hardware["platform"]}, PyTorch {hardware["torch"]}. Two CPU threads, one OpenCV thread, 12 warmups per model then 200 frames with rotating execution order. No GPU. Process peak {hardware["rss_bytes"]/2**20:.0f} MiB including all networks and images. Each cell shows median / p95 / p99 in ms. Pipeline starts with RGB and ends at probabilities. MACs count convolutions and linear layers per crop. Training wall times include concurrent jobs.</p>'+table(["ID","Weights","KiB","M MAC","One","Batch 64","Pose","Warp","Crop","Pipeline"],[[a["model"],a["params"],round(int(a["bytes"])/1024),round(int(a["macs"])/1e6,2),*[" / ".join(f'{float(a[k+"_"+str(p)]):.2f}' for p in [50,95,99]) for k in ("single","batch","pose","warp","crop","pipeline")]] for a in bench]))
    intro=(OUT/"interpretation.html").read_text() if (OUT/"interpretation.html").exists() else ""
    html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>ChessArm · Resolution</title><style>
    body{background:#f2f5f5;color:#142d40;font:16px/1.55 system-ui;margin:0 auto;max-width:1320px;padding:20px}header,section{background:white;border-radius:14px;margin-bottom:20px;padding:clamp(14px,3vw,38px)}header{background:#153547;color:white}h1{font-size:clamp(27px,4vw,52px);line-height:1.1}h2{margin-top:0;color:#006c62}p{max-width:96ch}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}td,th{white-space:nowrap;text-align:right;padding:8px}td:first-child,th:first-child{text-align:left;font-weight:650}th{background:#e5eeee}tr:nth-child(even),article{background:#f4f7f8}tr:hover{background:#e5f4ef}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:18px}.map{display:grid;grid-template-columns:repeat(9,1fr);text-align:center}.map span{padding:5px}svg{width:100%;font-size:14px}summary{cursor:pointer;font-weight:650;padding:9px}article{padding:15px;margin:12px 0}.flex{display:flex;gap:18px;flex-wrap:wrap;margin:12px 0}img{image-rendering:pixelated}details{border-bottom:1px solid #ddd}</style>
    <header>CHESSARM &nbsp; / &nbsp; EXPERIMENT 04<h1>What does a larger crop reveal?</h1>Direct extraction, interpolation and coordinate dependence on matched MuJoCo scenes</header>"""+intro+"".join(sections)
    (OUT/"ChessArm-Resolution.html").write_text(html)


if __name__=="__main__":report()
