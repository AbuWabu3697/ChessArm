"""Build the offline comparison from frozen predictions. No model selection here."""
import base64
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path("results/displacement")
PAIR = OUT/"paired"
NAMES = ("baseline","candidate")
CLASSES = ".PNBRQKpnbrqk"
TYPES = ["Empty","Pawn","Knight","Bishop","Rook","Queen","King"]
BANDS = ["0–2","2–5","5–8","8–10","10–12"]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{100*x:.2f}%"


def table(headers,rows):
    head = "".join(f"<th>{v}</th>" for v in headers)
    body = "".join("<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in rows)
    return f"<div class=scroll><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def graph(labels, series, maximum=1):
    def x(i):
        return 68+610*i/(len(labels)-1)
    def y(v):
        return 210-177*v/maximum
    out = ['<svg viewBox="0 0 744 262" role="img" aria-label="Comparison chart">']
    for v in np.linspace(0,maximum,5):
        tick = f"{v:.2f}" if maximum!=1 else f"{v:.0%}"
        out.append(f'<path d="M58 {y(v)} H700" stroke="#d5dee1"/><text x="48" y="{y(v)+5}" text-anchor="end">{tick}</text>')
    for i,label in enumerate(labels):
        out.append(f'<text x="{x(i)}" y="235" text-anchor="middle">{label}</text>')
    for j,(title,values) in enumerate(series.items()):
        c = ["#b65222","#006e70"][j]
        pts = " ".join(f"{x(i)},{y(v)}" for i,v in enumerate(values))
        out.append(f'<text x="{82+205*j}" y="17" fill="{c}" font-weight="700">{title}</text>')
        out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="3"/>')
        for i,v in enumerate(values):
            out.append(f'<circle cx="{x(i)}" cy="{y(v)}" r="4" fill="{c}"><title>{title} {v:.4f}</title></circle>')
    return "".join(out)+"</svg>"


def summary(rows, n):
    def total(key):
        return sum(int(r[key]) for r in rows)
    def timing(key):
        a = [float(r[key]) for r in rows]
        return f"{np.median(a):.2f} / {np.percentile(a,95):.2f}"
    moves = Counter(r["result"] for r in rows)
    return dict(squares=pct(total("correct")/(64*n)),occupied=pct(total("pieces")/total("occupied")),
        binary=pct(total("binary")/(64*n)),color=pct(total("color")/total("occupied")),
        grouped=pct(total("grouped")/(64*n)),boards=f'{total("perfect")}/{n} ({pct(total("perfect")/n)})',
        moves=f'{moves["correct"]}/{n} ({pct(moves["correct"]/n)})',
        abstained=moves["abstain"],wrong=moves["wrong"],rescued=sum(r["result"]=="correct" and r["perfect"]=="0" for r in rows),
        cnn=timing("cnn_ms"),end=timing("total_ms"))


def matrix(rows,name):
    a = np.zeros((13,13),int)
    for r in rows:
        a[CLASSES.index(r["true"]),CLASSES.index(r["pred"])] += 1
    np.savetxt(OUT/f"{name}_confusion.csv",a,fmt="%d",delimiter=",",header=",".join(CLASSES),comments="")
    scores,heat = [],[]
    for i,c in enumerate(CLASSES):
        p = a[i,i]/max(1,a[:,i].sum())
        recall = a[i,i]/a[i].sum()
        scores.append([pct(p),pct(recall),pct(2*p*recall/(p+recall)) if p+recall else "0%"])
        heat.append([c]+[f'<span style="background:rgba({("0,150,126" if i==j else "209,81,35")},{min(.5,4*v/a[i].sum())})">{v}</span>' for j,v in enumerate(a[i])])
    return scores,table(["Actual ↓",*CLASSES],heat)


def compare(squares, key, groups):
    rows,series = [],{name:[] for name in NAMES}
    for label,value in groups:
        data = [[r for r in squares[name] if r["true"]!="." and key(r)==value] for name in NAMES]
        assert len(data[0]) == len(data[1])
        scores = [np.mean([int(r["correct"]) for r in part]) for part in data]
        for name,v in zip(NAMES,scores):
            series[name].append(v)
        rows.append([label,len(data[0]),*map(pct,scores),f"{100*(scores[1]-scores[0]):+.2f}"])
    return table(["Group","Pieces","Baseline","Retrained","Δ points"],rows),series


def interval(frames):
    rng = np.random.default_rng(12005)
    draws = rng.integers(0,len(frames[0]),(10000,len(frames[0])))
    def get(i,k):
        return np.array([int(r[k]) for r in frames[i]])
    delta = get(1,"pieces")-get(0,"pieces")
    sizes = get(0,"occupied")
    boot = delta[draws].sum(1)/sizes[draws].sum(1)
    return "Improvement in exact occupied labels, %.2f percentage points (paired 95%% bootstrap interval %.2f to %.2f, 10,000 board resamples)." % (100*delta.sum()/sizes.sum(),*np.percentile(100*boot,[2.5,97.5]))


def examples(errors):
    def image(path):
        data = base64.b64encode(path.read_bytes()).decode()
        return f'<img alt="{path.name}" src="data:image/png;base64,{data}">'
    cards = []
    for name in NAMES:
        pool = sorted([r for r in errors if r["model"]==name and float(r["radius"] or 0)>=8],
                      key=lambda r:-float(r["confidence"]))
        used = set()
        for r in pool:
            if r["true"].lower() in used:
                continue
            used.add(r["true"].lower())
            folder = PAIR/r["frame"]
            cards.append(f'''<article><b>{name.title()} · frame {r["frame"]} · {r["square"]} · {r["true"]} → {r["pred"]} at {pct(float(r["confidence"]))}</b>
            <div class="imgs">{image(folder/"camera.png")}{image(folder/"rect.png")}{image(folder/(r["square"]+".png"))}</div>
            Right {float(r["dx"]):+.2f} mm · up {float(r["dy"]):+.2f} mm · yaw {float(r["yaw"]):.1f}° · clipped {pct(float(r["clipped"]))} · foreign pixels {r["foreign_px"]}<br>Neighbors {r["neighbors"] or "none"}</article>''')
            if len(used)==3:
                break
    return "".join(cards)


def main():
    rows = read(PAIR/"squares.csv")
    errors = read(PAIR/"errors.csv")
    sq = {name:[r for r in rows if r["model"]==name] for name in NAMES}
    frames,legacy = [[ [r for r in read(path/"frames.csv") if r["model"]==name] for name in NAMES]
                      for path in (PAIR,OUT/"legacy")]
    for path in (PAIR,OUT/"legacy"):
        assert not json.loads((path/"rejects.json").read_text()), "Report rejected frames separately before summarizing"
    assert len(sq["baseline"])==len(sq["candidate"])==12800
    assert all(a["frame"]==b["frame"] and a["square"]==b["square"] and a["true"]==b["true"]
               for a,b in zip(*sq.values()))
    assert all(a["frame"]==b["frame"] for a,b in zip(*frames))
    metrics = [summary(part,200) for part in frames]
    labels = ["All 64 squares","Exact occupied labels","Occupied vs empty","Correct color on occupied",
              "Empty / white / black","Perfect boards","Correct move","Withheld","Wrong move",
              "Correct move despite imperfect board","Crop + CNN, median / p95 ms","RGB to probabilities, median / p95 ms"]
    def paired(ms):
        return table(["Measure","Baseline","Retrained"],[[l,a,b] for l,a,b in zip(labels,*[list(m.values()) for m in ms])])
    displacement,lines = compare(sq,lambda r:int(r["band"]),[(s+" mm",i) for i,s in enumerate(BANDS)])
    rotation,_ = compare(sq,lambda r:int(float(r["yaw"])//90),[(f"{i*90}–{i*90+90}°",i) for i in range(4)])
    pos,_ = compare(sq,lambda r:r["position"],[(s.title(),s) for s in ("center","edge","corner")])
    pieces,_ = compare(sq,lambda r:r["true"].upper(),list(zip(TYPES[1:],CLASSES[1:7])))
    scores,heat = zip(*(matrix(sq[name],name) for name in NAMES))
    classes = table(["Label","n","Base P","Base R","Base F1","New P","New R","New F1"],
                    [[c,sum(r["true"]==c for r in sq["baseline"]),*scores[0][i],*scores[1][i]] for i,c in enumerate(CLASSES)])
    high = {k:[r for r in v if float(r["radius"] or 0)>=8] for k,v in sq.items()}
    clip,_ = compare(high,lambda r:float(r["clipped"])>=.05,[("Under 5% clipped",False),("≥5% clipped",True)])
    foreign,_ = compare(high,lambda r:int(r["foreign_px"])>=50,[("Under 50 foreign pixels",False),("≥50 foreign pixels",True)])
    errstats = []
    for name in NAMES:
        wrong = [r for r in errors if r["model"]==name]
        conf = np.array([float(r["confidence"]) for r in wrong])
        errstats.append([name,len(wrong),pct(conf.mean()),pct(np.median(conf)),pct(np.percentile(conf,95)),int((conf>=.9).sum())])
        print(name,metrics[NAMES.index(name)],errstats[-1])
        print(Counter((r["true"],r["pred"]) for r in wrong).most_common(8))
    print(interval(frames),lines)
    replay = read(OUT/"replay.csv")
    replays = []
    for name in NAMES:
        subset = [r for r in replay if r["model"]==name]
        replays.append([name,sum(r["label"]==r["piece"] for r in subset),sum(r["actual"]==r["detected"] for r in subset),
                        sum(not r["detected"] for r in subset),sum(bool(r["detected"]) and r["actual"]!=r["detected"] for r in subset)])
    print(replays)
    history = list(map(json.loads,open(OUT/"history.jsonl")))
    best = max(history,key=lambda r:r["val_accuracy"])
    epoch = [r["epoch"] for r in history]
    loss = graph(epoch,{k:[r[k] for r in history] for k in ("train_loss","val_loss")},1.2)
    curve = graph(epoch,{k:[r[k] for r in history] for k in ("train_accuracy","val_accuracy")})
    corner = [float(r["corner_error_px"]) for r in frames[0]]
    review = (OUT/"review.html").read_text() if (OUT/"review.html").exists() else ""
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ChessArm · Displacement study</title>
<style>
body{{font:16px/1.55 system-ui;color:#193043;margin:3% auto;padding:0 5%;max-width:950px;background:#fbfcfb}}
h1,h2,h3{{line-height:1.15;letter-spacing:-.025em}} h1{{font-size:clamp(32px,5vw,52px);margin:12px 0}}
h2{{margin-top:46px;border-top:1px solid #c7d6d7;padding-top:22px}} h3{{margin:26px 0 8px}}
header,b{{color:#006e70}}header{{letter-spacing:2px;font-size:13px;font-weight:700}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}}th,td{{text-align:right;padding:7px 6px;border-bottom:1px solid #d8e2e2;white-space:nowrap}}
td:first-child,th:first-child{{text-align:left}} th{{background:#183747;color:white}}td span{{display:block;padding:3px}}
.scroll{{overflow-x:auto;margin:10px 0 20px}}svg{{width:100%;font:14px system-ui;max-width:800px}}
article,aside{{background:#eaf3f1;padding:18px;margin:15px 0;border-radius:8px;break-inside:avoid}}
.imgs{{display:grid;grid-template-columns:1.4fr 1fr .6fr;gap:12px;align-items:center;margin:12px 0}}img{{width:100%}}img:last-child{{image-rendering:pixelated}}
@media print{{body{{font-size:12px}}table{{font-size:10px}}.scroll,svg{{break-inside:avoid}}}}
</style>
<header>CHESSARM &nbsp; / &nbsp; EXPERIMENT 01 &nbsp; / &nbsp; MUJOCO</header>
<h1>Reading displaced chess pieces</h1>
<p>200 unseen games · 12,800 square predictions per model · 4,746 occupied squares · one frozen YOLO Pose model</p>
<aside><b>{interval(frames)}</b><br>All 200 boards passed localization. Each pair used the same rendered RGB image and fitted grid.</aside>
<h2>01 &nbsp; Independent recognition</h2>
<h3>Exact occupied accuracy by radial displacement (mm)</h3>
{graph(BANDS,lines)}{displacement}
<p>Exact means both side and piece type are right. The original 56.7% measured one captured square in five special positions. The main experiment measures every occupied square on randomized boards.</p>
{paired(metrics)}
<p>The first six rows use image predictions alone. Binary occupancy collapses the highest-probability empty/white/black group. A missed piece also counts as an incorrect color. Gameplay separately receives the previous position and checks legal transitions, the 80% confidence floor and queen promotion handling. Withheld moves count against move accuracy. A correct move on an imperfect board measures how often prior knowledge compensates. A single image alone cannot identify move history.</p>
<p>Timing includes 64 squares per image on Apple silicon CPU, three PyTorch threads. Shared pose and grid time is included once per model in RGB-to-probability timing. Three warm-ups, alternating classifier order, no disk reads, simulator or chess validation timed.</p>
<h2>02 &nbsp; Where errors occur</h2>
{pieces}{rotation}{pos}
<p>Yaw is the sampled MuJoCo rotation modulo 360°, relative to each mesh’s default facing. Interior covers the inner 36 squares. The other groups contain 24 edge squares and four corners.</p>
<h3>Class precision, recall and F1</h3>
<p>Uppercase is White, lowercase is Black, N is knight and a dot means empty. Recall measures exact accuracy among actual members of that class.</p>
{classes}
<h3>Confusions · rows are actual, columns predicted</h3>
<h3>Baseline</h3>{heat[0]}<h3>Retrained</h3>{heat[1]}
<h3>Confidence on incorrect labels</h3>
{table(["Model","Errors","Mean","Median","95th percentile","≥90%"],errstats)}
<h2>03 &nbsp; Large offsets, 8–12 mm</h2>
{clip}{foreign}
<p>Clipping measures the share of a piece’s visible camera pixels projecting outside its own 32 × 32 input. Foreign pixels are sampled from other pieces in that crop, using nearest-neighbor render IDs. These masks were inspected after inference. Thresholds are descriptive. Piece type, location and crowding can confound these comparisons.</p>
<p>Mean corner error was {np.mean(corner):.3f} camera pixels, with a 95th percentile of {np.percentile(corner,95):.3f} across frame means. This measures the board plane. Tall pieces can project across square boundaries even with accurate corners.</p>
{review}
<h3>High-confidence errors</h3>
<p>For each model, the highest-confidence error from each of three distinct piece types at 8–12 mm. Left to right, camera image, rectified board with context, and exact input crop enlarged without smoothing. Adjacent occupied squares are listed below each example.</p>
{examples(errors)}
<h2>04 &nbsp; Regression checks</h2>
<h3>Prior 60 human drops on d5</h3>
{table(["Model","Exact d5 / 60","Move / 60","Withheld","Wrong"],replays)}
<p>Repeated positions from the original benchmark. Only the dropped piece was disturbed. No robot pickups were attempted. These cases are separate from the new test games.</p>
<h3>Original 100 low-displacement test frames</h3>
{paired([summary(part,100) for part in legacy])}
<h2>05 &nbsp; Training and controls</h2>
<p>800 training images, 100 validation images and 200 new test images. Training and validation reuse their respective baseline layouts, rotation angles, styles and noise seeds. Each split has distinct games, board layouts and render seeds. The new test games also exclude all 1,000 original layouts. Radial quotas apply per occupied piece. Positions are assigned in MuJoCo before ray tracing with non-overlap checks.</p>
<p>Same 32 × 32 RGB tiles, 24 pixels per square plus four on each side, five convolution blocks, normalized square coordinates, 13 outputs. AdamW, batch 256, cosine schedule 0.003 to 0.0002, class weights proportional to count raised to −0.4. Training uses projected corners. All reported test predictions use only estimated corners.</p>
<h3>Weighted cross-entropy by epoch</h3>{loss}
<h3>All-square accuracy by epoch</h3>{curve}
<p>Selected epoch {best["epoch"]} of 15 by validation accuracy ({pct(best["val_accuracy"])}). Training metrics use online batches. Validation uses the frozen network after each epoch. Only one training run per condition. The interval estimates test-game sampling uncertainty, excluding retraining variance or transfer to real hardware.</p>
{table(["Epoch","Train loss","Val loss","Train accuracy","Val accuracy","Val occupied"],[[r["epoch"],round(r["train_loss"],4),round(r["val_loss"],4),pct(r["train_accuracy"]),pct(r["val_accuracy"]),pct(r["val_occupied"])] for r in history])}
</html>'''
    (OUT/"ChessArm-Displacement.html").write_text(html)


if __name__=="__main__":
    main()
