"""Generate a self-contained report from the locked run."""
import base64,json
from collections import Counter,defaultdict
import numpy as np
from .bias_report import chart,heat,pct,table
from .bias_metrics import read,write,BANDS
from .hybrid_eval import CL,SQUARES,OUT,H,REG,FINAL,ALL

LABEL=dict(random="200 displaced legal boards",legal="120 legal boards",low="100 low-offset legal boards",
           d5="60 historical d5 drops",synthetic="320 balanced synthetic boards",
           finalLegal="200 new legal boards",finalSynthetic="320 new synthetic boards",probe="Single-piece relocations")
RATIOS=["75/25","50/50","25/75"]


def details(title,body):
    return f"<details><summary>{title}</summary>{body}</details>"


def maps(items):
    return '<div class=maps>'+''.join(items)+'</div>'


def distributions():
    data=read(OUT/"distribution.csv")
    count=Counter()
    totals=[]
    for j in range(1,4):
        subset=[r for r in data if int(r["pair"])==j]
        for r in subset:count[j,r["piece"],r["square"]]+=int(r["count"])
        totals.append([f"H{j} / H{j+3}",RATIOS[j-1],*[sum(int(r["count"]) for r in subset if r["source"]==g) for g in ("nat","bal")],
                       *[sum(int(r[f"band{k}"]) for r in subset) for k in range(5)]])
    return table(["Pair","Mix","Legal","Balanced",*BANDS],totals)+details("Training counts by piece and square",
        "".join(f"<h4>{c}</h4>"+maps([heat(RATIOS[j-1],{s:count[j,c,s] for s in SQUARES},200) for j in range(1,4)]) for c in CL[1:]))


def ci_table(k,choice):
    a=read(OUT/k/"intervals.csv")
    return table(["Difference","Measure","Δ pp","Lower","Upper"],[
        [r["model"]+" − "+r["ref"],r["metric"],*[f'{100*float(r[v]):+.2f}' for v in ["diff","lo","hi"]]]
        for r in a if ((r["model"]==choice and r["ref"] in ["U","B"]) or (r["model"] in H[3:] and r["ref"]==H[H.index(r["model"])-3]))
        and (r["metric"] in ("occupied","perfect","moves","far","knight","bishop") or (r["metric"]=="rare" and "synthetic" in k.lower()))])


def cases():
    output=[]
    for r in read(OUT/"examples.csv"):
        imgs=[]
        for file in ("camera","board","crop"):
            encoded=base64.b64encode((OUT/"examples"/r["tag"]/(file+".png")).read_bytes()).decode()
            imgs.append(f'<img alt="{file}" src="data:image/png;base64,{encoded}">')
        output.append(f'''<article><strong>{r["tag"]} · {r["piece"]} → {r["pred"]} · {pct(r["confidence"])}</strong>
        <div class=imgs>{"".join(imgs)}</div>Right {float(r["dx"]):+.2f} mm · up {float(r["dy"]):+.2f} mm · yaw {float(r["yaw"]):.1f}° · {r["agree"]}/11 models predicted this same label.</article>''')
    return "".join(output)


def training(names):
    output=[]
    for n in names:
        path=OUT/f"{n}.jsonl"
        hist=list(map(json.loads,open(path)))
        best=hist[-1]["selected"]
        curves=""
        for field in ("accuracy","loss"):
            series={k:[r[k] for r in hist] for k in ["train_"+field,"val_"+field]}
            curves+=chart([r["epoch"] for r in hist],series,1 if field=="accuracy" else max(map(max,series.values()))*1.05)
        output.append(details(f'{n} · seed {hist[0]["seed"]} · selected {best}/{len(hist)} · {hist[-1]["seconds"]/60:.1f} min',curves))
    return "".join(output)


def main():
    pick=json.loads((OUT/"selection.json").read_text())
    choice=pick["selected"]
    summary={(k,r["model"]):r for k in REG+FINAL for r in read(OUT/k/"summary.csv")}
    models=ALL+[choice+"_43",choice+"_44"]
    def metric(k,n,field):
        r=summary[k,n]
        v=float(r[field])
        return v/int(r["boards"]) if field in ("perfect","moves") else v
    def bench(k):
        return table(["Model","All","Occupied","Macro F1","Color","Binary","Perfect","Errors / board","N","B","10–12","Rare"],
            [[n,*[pct(summary[k,n][s]) for s in ("all","occupied","macro_f1","color","binary")],
              pct(metric(k,n,"perfect")),f'{metric(k,n,"errors"):.2f}',*[pct(summary[k,n][s]) for s in ("knight","bishop","far","rare")]] for n in ALL])
    def move_table(k):
        fail=defaultdict(Counter)
        for r in read(OUT/k/"moves.csv"):fail[r["model"]][r["cause"]]+=1
        return table(["Model","Right","Wrong","Held","On imperfect boards","Source","Dest.","Stationary","Floor","Ambiguous","Other"],
            [[n,*[summary[k,n][s] for s in ("moves","wrong","held","helped")],
              *[fail[n][c] for c in ("source","destination","stationary","confidence","ambiguous")],
              sum(fail[n][c] for c in ("no legal match","other changed","other"))+int(summary[k,n]["rejected"])] for n in ALL])
    def section(k):
        g={(r["model"],r["field"],r["label"]):r["accuracy"] for r in read(OUT/k/"groups.csv")}
        cls=read(OUT/k/"classes.csv")
        conf=read(OUT/k/"confusion.csv")
        extra=[]
        if k not in ("synthetic","finalSynthetic"):
            extra.append(move_table(k))
            extra.append(table(["Model","Source label","Target label","Source group","Target group","Group ECE"],
                [[n,*[pct(summary[k,n][s]) for s in ("src_label","dst_label","src_group","dst_group","group_ece")]] for n in ALL]))
        for field,labels in [("density",["sparse","mid","crowded"]),("region",["interior","edge","corner"]),("back_rank",["crowded"]),
                             ("band",BANDS),("yaw",["0","90","180","270"]),("rare_type",["P","N","B"])]:
            extra.append(table([field,*labels],[[n,*[pct(g.get((n,field,s))) for s in labels]] for n in ALL]))
        extra.append(table(["Model","Macro P","Macro R","N → P","N → B","B → N","Label ECE","CNN ms","Total ms","p95 ms"],
            [[n,*[pct(summary[k,n][s]) for s in ("macro_p","macro_r")],*[summary[k,n][s] for s in ("np","nb","bn")],pct(summary[k,n]["ece"]),
             *[f"{metric(k,n,s):.2f}" for s in ("cnn_ms","median_ms","p95_ms")]] for n in ALL]))
        extra.append(maps([heat(n,{s:g.get((n,"square",s)) for s in SQUARES}) for n in ALL]))
        counts=defaultdict(Counter)
        for r in read(OUT/k/"frames.csv"):
            if r["errors"]:
                i=int(r["errors"])
                counts[r["model"]][min(5,i)]+=1
        extra.append(table(["Errors","0","1","2","3","4","≥5"],[[n,*[counts[n][i] for i in range(6)]] for n in ALL]))
        for n in ALL:
            t=table(["Class","Support","Precision","Recall","F1"],[[r["label"],r["n"],pct(r["precision"]),pct(r["recall"]),pct(r["f1"])] for r in cls if r["model"]==n])
            t+=table(["Truth ↓",*CL],[[r["actual"],*[r[c] for c in CL]] for r in conf if r["model"]==n])
            extra.append(details(n+" · classes and confusion counts",t))
        return "<h3>"+LABEL[k]+"</h3>"+bench(k)+details("Moves, calibration, density, squares, class metrics, latency and confusion matrices","".join(extra))+details("Paired board bootstrap · 95% intervals",ci_table(k,choice))
    def ratio(k):
        return chart(RATIOS,{"xy":[metric(k,n,"occupied") for n in H[:3]],"pixels":[metric(k,n,"occupied") for n in H[3:]]})
    plots="".join(f"<h4>{LABEL[k]} · occupied accuracy</h4>"+ratio(k) for k in FINAL)
    groups={(r["model"],r["field"],r["label"]):float(r["accuracy"]) for r in read(OUT/"finalLegal/groups.csv")}
    plots+="<h4>Final legal · displacement in mm</h4>"+chart(BANDS,{n:[groups[n,"band",s] for s in BANDS] for n in ("B","U","D",*pick["pair"])})
    plots+="<h4>Final legal · occupied class recall</h4>"+chart(["Pawn","Knight","Bishop","Rook","Queen","King"],{n:[groups[n,"type",s] for s in "PNBRQK"] for n in ("B","U","D",*pick["pair"])})
    sens=read(OUT/"sensitivity.csv")
    def sensitivity(subsets):
        return table(["Model","Group","Flips","Δ max","Mean |Δ max|","Δ true","Total variation","Lost","Fixed"],
            [[r["model"],r["group"],*[pct(r[s]) for s in ("flip","top_delta","abs_top_delta","truth_delta","total_variation","broken","fixed")]]
             for r in sens if r["group"] in subsets])
    reloc=read(OUT/"relocation.csv")
    def consistency(n,k):
        a=[Counter(r[k] for r in reloc if r["model"]==n and r["piece"]==c) for c in CL[1:]]
        return sum(max(t.values()) for t in a)/sum(sum(t.values()) for t in a)
    physical=table(["Model","Target accuracy","Modal agreement","Fixed xy accuracy","Fixed agreement"],[
        [n,pct(metric("probe",n,"occupied")),pct(consistency(n,"prediction")),
         *([pct(np.mean([r["fixed"]==r["piece"] for r in reloc if r["model"]==n])),pct(consistency(n,"fixed"))] if n not in ["D",*H[3:]] else ["—","—"])] for n in ALL])
    validation=table(["Model","Score","Legal","Synthetic","Rare","N/B","10–12","Low","Perfect","Moves"],
        [[r["model"],*[pct(r[s]) for s in ("score","legal","synthetic","rare","nb","far","low","perfect","moves")]] for r in read(OUT/"validation.csv")])
    seedrows=[]
    for k in FINAL:
        for n in [choice,*models[-2:]]:
            seedrows.append([k,n,*[pct(metric(k,n,s)) for s in ("occupied","perfect","rare","knight","bishop","far")],pct(metric(k,n,"moves")) if k=="finalLegal" else "—"])
    seeds=table(["Set","Run","Occupied","Perfect","Rare","N","B","10–12","Moves"],seedrows)
    thresholds=table(["Model","Threshold","Right","Wrong","Held"],[[r[s] for s in ("model","threshold","correct","wrong","held")] for r in read(OUT/"thresholds.csv")])
    d5=table(["Model","Target","Perfect boards","Moves"],[[n,pct(metric("d5",n,"d5")),summary["d5",n]["perfect"],summary["d5",n]["moves"]] for n in ALL])
    front=[]
    for n in ALL:
        v=[metric("finalLegal",n,k) for k in ("occupied","perfect","moves","far","knight","bishop")]+[metric("finalSynthetic",n,"rare")]
        front.append(v)
    arr=np.array(front)
    pareto=[n for n,v in zip(ALL,arr) if not np.any((arr>=v).all(1)&(arr>v).any(1))]
    write(OUT/"pareto.csv",[dict(model=n,optimal=n in pareto) for n in ALL])
    narrative=(OUT/"review.html").read_text() if (OUT/"review.html").exists() else ""
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ChessArm · Hybrid training</title>
<style>
body{{font:16px/1.54 system-ui;color:#163549;background:#fcfcfa;max-width:1080px;margin:auto;padding:4% 4% 10%}}
header,h4,strong{{color:#056c64}}header{{letter-spacing:2px;font-weight:700;font-size:12px}}
h1,h2,h3{{letter-spacing:-.025em;line-height:1.14}}h1{{font-size:clamp(30px,5vw,50px);margin:12px 0 24px}}h2{{border-top:2px solid #b1ccc4;margin-top:46px;padding-top:22px}}h3{{margin:28px 0 10px}}
article,aside,details{{padding:16px;background:#e8f3ef;border-radius:10px;margin:14px 0}}details{{background:#f2f5f5;border:1px solid #d0dedc}}summary{{cursor:pointer;font-weight:650}}
table{{font-size:13px;font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse}}td,th{{padding:7px 6px;text-align:right;white-space:nowrap;border-bottom:1px solid #d3ddde}}td:first-child,th:first-child{{text-align:left}}th{{background:#18384c;color:white}}.scroll{{overflow:auto;margin:14px 0}}svg{{font:14px system-ui;width:100%;max-width:860px}}
.maps,.imgs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(275px,100%),1fr));gap:14px}}.map{{display:grid;grid-template-columns:repeat(9,1fr);gap:1px;text-align:center;font-size:11px;max-width:355px}}.map span,.map b{{padding:4px 0}}.imgs{{grid-template-columns:1.4fr 1fr .55fr;align-items:center;margin:12px 0}}img{{width:100%}}img:last-child{{image-rendering:pixelated}}a{{color:#086a71}}nav{{display:flex;gap:20px;flex-wrap:wrap}}
</style>
<header>CHESSARM &nbsp; / &nbsp; EXPERIMENT 03 &nbsp; / &nbsp; MUJOCO</header>
<h1>Mixing legal positions and balanced placements</h1>
<nav><a href="#result">Confirmation</a><a href="#validation">Selection</a><a href="#xy">Coordinates</a><a href="#chess">Moves</a><a href="#data">Training</a><a href="#reg">Regression</a></nav>
<p>A is the original model, B used displaced pieces, U used frequency-weighted synthetic placements and C/D used uniform placements with and without coordinates. H1–H3 use explicit coordinates. H4–H6 receive only RGB crops. Ratios are legal / balanced. All predictions in the main tables use the primary seed.</p>
{narrative}
<h2 id="result">01 &nbsp; Final confirmation</h2>
<p>These two new sets were excluded from training, ratio choice, checkpoint choice and threshold diagnostics. All 64 squares count for exact reconstruction. Rare pairs occurred fewer than five times in the original training split. N and B denote knight and bishop. Perfect is the fraction of boards with all 64 labels correct. A dot denotes empty. Uppercase is White.</p>
{''.join(section(k) for k in FINAL)}
{plots}
<p>Bootstrap intervals use 5,000 paired board resamples. An occupied-accuracy lower bound above −1 percentage point meets the proposed non-inferiority criterion. These are pointwise intervals, without multiple-comparison correction or training-seed uncertainty.</p>
<p>Non-dominated models on final legal occupied accuracy, perfect boards, moves, knight, bishop, 10–12 mm and final synthetic rare accuracy are <strong>{", ".join(pareto)}</strong>. A model is dominated if another is at least as good on every listed metric and better on one. This descriptive analysis does not change the validation selection.</p>
<h2 id="validation">02 &nbsp; Selection and training variability</h2>
<p>Each run saved the minimum class-balanced validation loss. Among hybrids, the best pair-average validation score chose the ratio. Weights were 25% legal occupied, 10% synthetic occupied, 15% synthetic rare, 10% knight/bishop, 10% at 10–12 mm, 10% low offset, 10% perfect legal boards and 10% assisted legal moves. The visual-only model was preferred within 1 point on legal labels, 0.5 on score, 5 each on moves and perfect boards and 3 on rare accuracy. Validation used 100 new legal, 320 existing synthetic and 100 low-offset boards. Primary selection was <strong>{choice}</strong>.</p>
{validation}
<h3>Selected configuration · independent initializations</h3>
{seeds}
<p>The unsuffixed model used seed 42. Suffixes are repeat seeds. These repeats quantify variability only for the selected configuration. They did not replace the locked checkpoint.</p>
<h2 id="xy">03 &nbsp; Position sensitivity</h2>
<p>Each occupied regression synthetic crop was evaluated at the other 63 coordinate pairs. Top confidence is the maximum predicted class probability. Total variation is half the sum of absolute probability changes across classes. Lost and fixed are fractions of all substitutions. D and H4–H6 have no coordinate input.</p>
{sensitivity(["all","rare","common"])}{details("Sensitivity by piece class",sensitivity(CL[1:]))}
<h3>Physical relocation</h3>
{physical}
<p>For each colored piece, 64 single-piece views share camera, lighting, pose and displacement. Modal agreement measures how often the prediction equals the most frequent prediction for that piece. Fixed xy substitutes d4 at every location while moving the actual piece. Residual variation can reflect perspective, square color and other visual cues. These isolated scenes exclude neighboring occlusion, so they cannot identify its effect in crowded games.</p>
<h2 id="chess">04 &nbsp; Why moves stop</h2>
<p>The move matcher sees the previous verified position only after classification. It groups the 13 probabilities into empty, White and Black and requires a unique legal match and at least 80% grouped confidence everywhere, with the existing queen-promotion exception. Source, destination and stationary columns count grouped mismatches in that priority order. Floor means correct groups with an insufficient minimum confidence. Other includes changes such as a rook during castling. The detailed move files include overlapping errors. No confidence or gameplay rule was changed.</p>
<h3>Historical 200 legal boards</h3>{move_table("random")}
<h3>Final 200 legal boards</h3>{move_table("finalLegal")}
<h3>Historical d5 target versus full board</h3>{d5}
{details("Validation-only threshold sweep · 100 legal boards",thresholds)}
<p>ECE is the weighted absolute accuracy–confidence gap in ten equal-width bins. The archive contains label and group confidence summaries, individual mismatch locations and all 13 probabilities. A correct move despite a wrong board is counted when at least one exact square label is wrong.</p>
<h2 id="data">05 &nbsp; Actual training mix</h2>
{distributions()}
<p>Heatmap colors saturate at 200. Every pair shares occupied crops and training order. Each epoch uses the same 6,400 negatives across configurations, 100 per square, equally divided between legal and balanced source sets. MuJoCo geometry, Embree rendering, grid fitting, YOLO Pose, 24 pixels per square and four pixels of context per side were retained. Each model used the existing visual extractor. The pixel-only head removes the final two xy inputs.</p>
<p>Seed 42, AdamW, batch 256, 325 steps per epoch, cosine decay 0.003 to 0.0002 over ten epochs and patience three. The same inverse-frequency exponent −0.4 gives different class weights as proportions change. Online training loss and class-balanced validation loss have different weighting. CPU durations include concurrent jobs and exclude rendering. Latencies use rotating model order and shared pose timing.</p>
{training(models[5:])}
<h2 id="reg">06 &nbsp; Regression benchmarks</h2>
<p>These datasets informed previous work. Repeated d5 setups and related low-offset boards make their board-level intervals exploratory. Sparse is ≤16 pieces, crowded ≥28. Crowded back ranks have ≥6 pieces. Yaw labels are lower bounds in degrees, in 90° bands.</p>
{''.join(section(k) for k in REG if k!="probe")}
<h2>07 &nbsp; Errors for {choice}</h2>
<p>First available error per selected type in each set. New cases are at 10–12 mm. Left to right, the original camera image, fitted board and exact enlarged crop. Offset signs are relative to White’s board view. Model agreement is descriptive and does not establish the cause of an error.</p>
{cases()}</html>'''
    (OUT/"ChessArm-Hybrid.html").write_text(html)


if __name__=="__main__":main()
