"""Offline HTML review with heatmaps, case drill-downs and paired estimates."""
import base64
import json
import numpy as np
from .bias_metrics import OUT,CL,NAMES,SETS,SQUARES,BANDS,REGIONS,read
from .displaced_report import table

LABELS=dict(A="Original",B="Displacement",U="Frequency control",C="Balanced + xy",D="Balanced visual")
BENCH=dict(random="200 displaced legal boards",d5="60 historical drops",low="100 low-offset boards",
           synthetic="320 balanced synthetic boards",legal="120 fresh legal boards",probe="768 single-piece renders")
COLORS=["#a56036","#2255ab","#857083","#00836f","#cb3565"]
PIECES=["Empty","Pawn","Knight","Bishop","Rook","Queen","King"]


def pct(x):
    return f"{float(x):.2%}" if x!="" and x is not None else "—"


def chart(labels,series,maximum=1):
    x=lambda i:60+640*i/(len(labels)-1)
    y=lambda v:230-183*float(v)/maximum
    out=['<svg viewBox="0 0 760 270" role="img">']
    for v in np.linspace(0,maximum,5):
        label=f"{v:.2f}" if maximum!=1 else f"{v:.0%}"
        out.append(f'<path d="M55 {y(v)}H720" stroke="#d9e2df"/><text x="49" y="{y(v)+4}" text-anchor="end">{label}</text>')
    for i,label in enumerate(labels):
        out.append(f'<text x="{x(i)}" y="255" text-anchor="middle">{label}</text>')
    for j,(name,a) in enumerate(series.items()):
        color=COLORS[NAMES.index(name)] if name in NAMES else COLORS[j]
        points=" ".join(f"{x(i)},{y(v)}" for i,v in enumerate(a))
        out.append(f'<text x="{60+j*655/len(series)}" y="21" fill="{color}" font-weight="700">{name}</text>')
        out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.6"/>')
        for i,v in enumerate(a):
            out.append(f'<circle cx="{x(i)}" cy="{y(v)}" r="3.2" fill="{color}"><title>{name} {v}</title></circle>')
    return "".join(out)+"</svg>"


def heat(title,values,limit=1):
    cells=[]
    for rank in range(8,0,-1):
        cells.append(f"<b>{rank}</b>")
        for file in "abcdefgh":
            s=file+str(rank)
            v=values.get(s)
            alpha=0 if v is None else min(1,float(v)/limit)**.65
            text="–" if v is None else (str(v) if limit!=1 else str(round(100*float(v))))
            color="white" if alpha>.57 else "#183446"
            cells.append(f'<span title="{s} · {text}" style="background:rgba(0,105,97,{alpha:.3f});color:{color}">{text}</span>')
    return f'<div><strong>{title}</strong><div class=map>'+''.join(cells)+'<b></b>'+''.join(f'<b>{s}</b>' for s in "abcdefgh")+'</div></div>'


def distributions():
    dist={}
    for key in ("boards","displaced","control","balanced"):
        dist[key]={(r["class"],r["square"]):int(r["count"]) for r in read(OUT/f"{key}_distribution.csv")}
    assert dist["boards"]==dist["displaced"]
    output=[table(["Class","A","B","U","C / D"],[[c,*[d[c,"all"] for d in dist.values()]] for c in CL])]
    for c in CL[1:]:
        maps=[heat(k,{s:dist[d][c,s] for s in SQUARES},100) for k,d in
              (("A & B","boards"),("U","control"),("C & D","balanced"))]
        output.append(f'<h4>{"White" if c.isupper() else "Black"} {PIECES[CL.index(c.upper())]}</h4><div class=maps>'+''.join(maps)+'</div>')
    return ''.join(output)


def failure(r,key,n):
    path=OUT/key/f'{n}_{r["frame"]}_{r["square"]}'
    imgs=[]
    for item in ("camera","board","crop"):
        data=base64.b64encode((path/f"{item}.png").read_bytes()).decode()
        imgs.append(f'<img alt="{item}" src="data:image/png;base64,{data}">')
    predictions=" · ".join(f'{m} {r[m]} ({float(r[m+"_conf"]):.1%})' for m in NAMES)
    return f'''<article><strong>{key} / {r["frame"]} / {r["square"]} · true {r["true"]}</strong>
    <div class=imgs>{"".join(imgs)}</div>{predictions}<br>Right {float(r["dx"]):+.2f} mm · up {float(r["dy"]):+.2f} mm · yaw {float(r["yaw"]):.1f}°</article>'''


def main():
    summary={(r["dataset"],r["model"]):r for r in read(OUT/"summary.csv")}
    groups={(r["dataset"],r["model"],r["field"],r["label"]):r for r in read(OUT/"groups.csv")}
    classes={(r["dataset"],r["model"],r["label"]):r for r in read(OUT/"classes.csv")}
    matrices=read(OUT/"confusion.csv")
    sensitivity=read(OUT/"sensitivity.csv")
    ci=read(OUT/"intervals.csv")
    def val(k,n,field,label):
        return groups.get((k,n,field,label),{}).get("accuracy")
    def group_table(k,field,labels):
        return table(["Group","n",*NAMES],[[label,groups.get((k,"A",field,label),{}).get("n","—"),
                      *[pct(val(k,n,field,label)) for n in NAMES]] for label in labels])
    def main_table(k):
        def row(n):
            r=summary[k,n]
            return [n,*[pct(r[s]) for s in ("accuracy","occupied","color","binary","macro_p","macro_r","macro_f1")],r["perfect"],r["rejects"]]
        return table(["Model","All","Occupied","Color","Binary","Macro P","Macro R","Macro F1","Perfect","Rejected"],[row(n) for n in NAMES])
    def details(k):
        content=[]
        if k!="synthetic":
            content+=["<h4>Assisted moves · correct prior for each frame</h4>",table(["Model","Correct","Wrong","Unresolved","Correct on imperfect board"],
                [[n,*[summary[k,n][a] for a in ("move","wrong","unresolved","helped")]] for n in NAMES])]
        content+=["<h4>Occupied accuracy by piece, region and baseline exposure</h4>",group_table(k,"type","PNBRQK"),
            group_table(k,"region",REGIONS),group_table(k,"frequency",["rare","common"]),
            "<h4>Displacement in mm and yaw in degrees (lower bound, 90° bins)</h4>",
            group_table(k,"radius",BANDS),group_table(k,"yaw",["0","90","180","270"])]
        content+=["<h4>Confusion counts and latency in milliseconds</h4>",table(["Model","N → P","N → B","B → N","CNN median","Total median","Total p95"],
            [[n,*[summary[k,n][j] for j in ("n_to_p","n_to_b","b_to_n")],*[round(float(summary[k,n][j]),2) for j in ("cnn_ms","total_ms","p95_ms")]] for n in NAMES])]
        content+=["<h4>Occupied accuracy by square (%)</h4><div class=maps>",
                  *[heat(n,{s:val(k,n,"square",s) for s in SQUARES}) for n in NAMES],"</div>"]
        for n in NAMES:
            content.append(f"<details><summary>{n} · class metrics and confusion counts</summary>")
            content.append(table(["Piece","Count","Precision","Recall","F1"],[[c,classes[k,n,c]["count"],
                    *[pct(classes[k,n,c][j]) for j in ("precision","recall","f1")]] for c in CL]))
            content.append("<p>Rows are true classes. Columns are predictions.</p>")
            content.append(table(["Actual",*CL],[[r["actual"],*[r[c] for c in CL]] for r in matrices if r["dataset"]==k and r["model"]==n]))
            content.append("</details>")
        content.append("<details><summary>Paired 95% intervals · percentage points</summary>")
        content.append(table(["Difference","Measure","Delta","Lower","Upper"],[[r["comparison"],r["metric"],*[f'{float(r[j])*100:+.2f}' for j in ("delta","lo","hi")]] for r in ci if r["dataset"]==k]))
        content.append("</details>")
        return "".join(content)
    history={"B":list(map(json.loads,open("results/displacement/history.jsonl")))}
    for n in "UCD":
        history[n]=list(map(json.loads,open(OUT/f"{n}.jsonl")))
    training=[]
    for n,rows in history.items():
        selected=rows[-1].get("selected",14)
        chosen=rows[selected-1]
        training.append(f'<h3>{n} · selected epoch {selected} of {len(rows)}</h3>')
        training.append(f'<p>Selected validation accuracy {pct(chosen["val_accuracy"])} · validation loss {chosen["val_loss"]:.3f} · elapsed training time {round(rows[-1]["seconds"])} s</p>' if n!="B" else "<p>Historical run selected by validation accuracy. Duration unavailable.</p>")
        for metric in ("loss","accuracy"):
            series={k:[r[k] for r in rows] for k in ("train_"+metric,"val_"+metric)}
            training.append(chart(list(range(1,len(rows)+1)),series,1 if metric=="accuracy" else max(max(v) for v in series.values())*1.05))
    charts=chart(BANDS,{n:[val("random",n,"radius",s) for s in BANDS] for n in NAMES})
    replay=read(OUT/"d5/predictions.csv.gz")
    replay=[r for r in replay if r["square"]=="d5"]
    focus=table(["Model","Exact / 60","P / 12","N / 12","B / 12","R / 12","Q / 12","N → P","N → B","Moves"],
          [[n,sum(r[n]==r["true"] for r in replay),*[sum(r[n]==r["true"]==p for r in replay) for p in "PNBRQ"],
            *[sum(r["true"]=="N" and r[n]==p for r in replay) for p in "PB"],summary["d5",n]["move"]] for n in NAMES])
    examples=[]
    for key in ("d5","random"):
        used=set()
        for r in read(OUT/key/"predictions.csv.gz"):
            for n in "CDB":
                path=OUT/key/f'{n}_{r["frame"]}_{r["square"]}'
                if path.exists() and r["true"].upper() not in used:
                    examples.append(failure(r,key,n))
                    used.add(r["true"].upper())
    sens=table(["Model","Subset","Changes","Right → wrong","Wrong → right","Mean Δ top","Mean |Δ top|","Mean Δ true"],
        [[r["model"],r["label"],pct(r["flip"]),r["correct_to_wrong"],r["wrong_to_correct"],
          *[pct(r[j]) for j in ("delta","abs_delta","true_delta")]] for r in sensitivity if r["group"] in ("all","frequency")])
    worst=[]
    for n in "ABUC":
        candidates=[r for r in sensitivity if r["model"]==n and r["group"]=="from_to"]
        for r in sorted(candidates,key=lambda r:-int(r["correct_to_wrong"]))[:3]:
            worst.append([n,r["label"],r["correct_to_wrong"],r["wrong_to_correct"],pct(r["flip"])])
    worst=table(["Model","From → to","Right → wrong","Wrong → right","Flips"],worst)
    probe=group_table("probe","type","PNBRQK")+group_table("probe","region",REGIONS)
    maps="".join("<h4>"+c+"</h4><div class=maps>"+"".join(heat(n,{s:val("synthetic",n,"combination",c+s) for s in SQUARES}) for n in NAMES)+"</div>" for c in CL[1:])
    narrative=(OUT/"review.html").read_text() if (OUT/"review.html").exists() else ""
    blocks=[]
    for k in SETS:
        blocks.append(f'<h3>{BENCH[k]}</h3>'+main_table(k)+f'<details><summary>View breakdowns, confusion matrices and intervals</summary>{details(k)}</details>')
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ChessArm · Position bias experiment</title>
<style>
body{{font:16px/1.54 system-ui;color:#172f42;background:#fbfcfa;max-width:1050px;margin:auto;padding:4% 4% 10%}}
header,h4,strong{{color:#00695f}}header{{letter-spacing:2px;font-weight:700;font-size:12px}}
h1,h2,h3{{letter-spacing:-.025em;line-height:1.14}}h1{{font-size:clamp(32px,5vw,54px);margin:12px 0 24px}}h2{{border-top:2px solid #bccdcc;margin-top:46px;padding-top:22px}}h3{{margin:28px 0 10px}}
article,aside,details{{padding:16px;background:#eaf2f0;border-radius:10px;margin:14px 0}}details{{background:#f2f5f5;border:1px solid #d0dedc}}summary{{cursor:pointer;font-weight:650}}
table{{font-size:14px;font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse}}td,th{{padding:7px 6px;text-align:right;white-space:nowrap;border-bottom:1px solid #d3ddde}}td:first-child,th:first-child{{text-align:left}}th{{background:#1a3848;color:white}}.scroll{{overflow:auto;margin:14px 0}}svg{{font:14px system-ui;width:100%;max-width:860px}}
.maps,.imgs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(270px,100%),1fr));gap:14px}}.map{{display:grid;grid-template-columns:repeat(9,1fr);gap:1px;text-align:center;font-size:11px;max-width:355px}}.map span,.map b{{padding:4px 0}}.imgs{{grid-template-columns:1.4fr 1fr .55fr;align-items:center;margin:12px 0}}img{{width:100%}}img:last-child{{image-rendering:pixelated}}a{{color:#086a71}}
</style>
<header>CHESSARM &nbsp; / &nbsp; PERCEPTION STUDY 02 &nbsp; / &nbsp; MUJOCO</header>
<h1>Does square location help the CNN?</h1>
<p>{' &nbsp; · &nbsp; '.join(f'<strong>{n}</strong> {LABELS[n]}' for n in NAMES)}</p>
{narrative}
<h2>01 &nbsp; Displaced legal boards</h2>
<p>Exact class and color on occupied squares by radial offset, in millimeters. The 200 frames were held out of training and revisited after Experiment 1. See the fresh legal set below for an independent check.</p>
{charts}{group_table("random","radius",BANDS)}{group_table("random","type","PNBRQK")}
<h3>Original d5 experiment</h3>{focus}
<p>These counts score only the placed piece on d5. The d5 board table below includes all 64 squares. The 60 drops repeat five layouts and include identical centered controls.</p>
<h2>02 &nbsp; Coordinate intervention</h2>
<p>Hold each of 7,680 occupied synthetic crops fixed and supply each of the other 63 coordinate pairs to the head. Each coordinate-enabled model receives 483,840 substitutions. Changes are label flips. Confidence deltas compare the new and original maximum probabilities and the probabilities assigned to the true class. Rare means fewer than five exposures at the true square in the historical training data. D has no coordinate input.</p>
{sens}
<h3>Highest counts of correct predictions lost</h3>
<p>Each ordered square pair has 120 occupied crops. These deliberate mismatches test sensitivity. They do not measure real camera placement errors.</p>
{worst}
<h3>Physical relocation with fixed pose</h3>
<p>Each of 12 colored pieces appears alone at all 64 locations. Within a class the camera, lighting, yaw and 3 mm right / 4 mm up offset are fixed. Only the occupied square is scored. Background color and perspective can still vary.</p>
{probe}
<h2>03 &nbsp; Benchmark results</h2>
<p>All and occupied require exact labels. Color counts misses as errors on occupied squares. Binary compares empty against occupied after the gameplay probability grouping. Macro scores average per-class precision, recall and F1 over supported labels. Perfect counts complete 64-square matches. Rejected counts failed pose estimates. Percentages for square metrics use localized frames. Move denominators include all frames. Ground truth is reserved for scoring and the prior enters only the separate assisted calculation.</p>
{''.join(blocks)}
<p>Intervals use 5,000 paired board resamples. Repeated d5 layouts and multiple low-offset positions per game make these exploratory. They exclude uncertainty from training seeds. RGB timing includes pose, rectification and CNN, excluding file access, chess logic and rendering. All models share a single grid fit per image and rotate timing order.</p>
<h2>04 &nbsp; Position coverage</h2>
<p>Counts per class and square, darker at higher counts, saturating at 100. A and B have identical training layouts. The empty class has 128,000 available crops for each new run, sampled down to 6,400 per epoch, 100 per square.</p>
<details open><summary>Training frequency maps for all 12 pieces</summary>{distributions()}</details>
<details><summary>Balanced synthetic test accuracy (%) · 10 observations per cell</summary>{maps}</details>
<h2>05 &nbsp; Selected errors</h2>
<p>First saved examples per type across the new models and B. Original camera frame, rectified RGB and exact 32 × 32 input enlarged. Predictions include confidence. Uppercase represents White and a dot means empty.</p>
{''.join(examples)}
<h2>06 &nbsp; Training curves</h2>
<p>Loss followed by accuracy, indexed by epoch. C, D and U use the same validation set and class-balanced validation loss for selection. Online training uses sampled batches. B used the historical weighted loss and validation split. A has no archived epoch log. All new runs use seed 42, AdamW, batch 256 and cosine decay from 0.003 to 0.0002. The ten-epoch cap gives 3,250 updates versus 3,000 previously. Patience is three epochs.</p>
{''.join(training)}
<p>U uses the same occupied squares and camera styles as C and D, drawing class identities from historical per-square frequencies with smoothing and inventory caps. Within the new training design, C vs U tests balancing, and D vs C tests removing xy. U and C use the same weighting formula, so their realized class weights differ. B vs C also changes sample count, negative sampling and layout realism. All results are simulated.</p></html>'''
    (OUT/"ChessArm-Position-Bias.html").write_text(html)


if __name__=="__main__":
    main()
