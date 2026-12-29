"""Resume the staged study. Existing completed checkpoints remain immutable."""
import json,sys,subprocess
from .resolution import OLD,OUT,NEW,MATCH,CACHE


def run(stage,*args):
    subprocess.run([sys.executable,"-m","vision.resolution_"+stage,*args],check=True)


def main():
    if not (OUT/"audit.json").exists():run("cache")
    for group in [NEW[:3],NEW[3:]]:
        if not all((OUT/(n+".done")).exists() for n in group):run("train",*group)
    if not (OUT/"shortlist.json").exists():run("eval","select")
    pair=json.loads((OUT/"shortlist.json").read_text())
    repeats=list(dict.fromkeys(pair+NEW+list(MATCH.values())))
    for seed in ("43","44"):
        missing=[n for n in repeats if not any((d/f"{n}_{seed}.done").exists() for d in (OUT,OLD))]
        for i in range(0,len(missing),3):run("train",*missing[i:i+3],"--seed",seed)
    if not (OUT/"selection.json").exists():run("eval","lock")
    if not (CACHE/"camera896/labels.jsonl").exists():run("data")
    run("eval","test")
    run("bench")
    run("metrics")
    run("paired")
    run("diag")
    run("report")


if __name__=="__main__":main()
