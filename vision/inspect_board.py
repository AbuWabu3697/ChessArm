"""Try the locally trained model on one validation frame."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from PIL import Image
from .baseline import predict


def inspect(index):
    root=Path("vision/data/boards")
    rows=[r for r in map(json.loads,(root/"labels.jsonl").read_text().splitlines()) if r["split"]=="val"]
    if not 0<=index<len(rows):
        raise SystemExit(f"Choose an index between 0 and {len(rows)-1}")
    row=rows[index]
    path=root/row["image"]
    model=joblib.load("vision/models/baseline/occupancy.joblib")
    with Image.open(path) as image:
        seen=predict(model,np.asarray(image),row["corners"])
    print(path, "   w = white, b = black, . = empty")
    for rank in "87654321":
        print(rank, " ".join(seen[f+rank] for f in "abcdefgh"))
    print("  a b c d e f g h")
    errors=[s for s in seen if seen[s]!=row["occupancy"][s]]
    print(f"{64-len(errors)}/64 correct using supplied corners")
    for s in errors:
        print(s, "predicted",seen[s],"expected",row["occupancy"][s])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index",type=int,nargs="?",default=0)
    inspect(parser.parse_args().index)
