"""Post-test diagnostic only. Hold inferred geometry fixed and remove neighbors."""
from concurrent.futures import ProcessPoolExecutor
import csv
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import generate_dataset as gen
from .displaced_eval import OUT, ROOT, models, write_csv, localize, CLASSES


def render(job):
    row, omitted = job
    # Same JPEG codec as gen.save. The original labels are discarded.
    image = gen.scene.render(dict(row, omit_neighbors=omitted))
    stream = BytesIO()
    Image.fromarray(image).save(stream,format="JPEG",quality=95,subsampling=0)
    return cv2.imdecode(np.frombuffer(stream.getvalue(),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1].copy()


def main():
    errors = list(csv.DictReader(open(OUT/"paired/errors.csv")))
    records = {Path(r["image"]).stem:r for r in map(json.loads,open(ROOT/"labels.jsonl")) if r["split"]=="test"}
    cases = [r for r in errors if r["model"]=="candidate" and float(r["radius"] or 0)>=8 and r["neighbors"]]
    jobs = [(records[r["frame"]],[s[:2] for s in r["neighbors"].split()]) for r in cases]
    detector,nets = models()
    rows = []
    with ProcessPoolExecutor(3,initializer=gen.init,initargs=(448,)) as pool:
        for r, (record,_), clean in zip(cases,jobs,pool.map(render,jobs)):
            rgb = cv2.cvtColor(cv2.imread(str(ROOT/record["image"])),cv2.COLOR_BGR2RGB)
            quad,_ = localize.refine(rgb,localize.corners(detector,rgb))
            i = gen.chess.parse_square(r["square"])
            original = localize.classify(nets["candidate"],rgb,quad)[i]
            assert CLASSES[original.argmax()]==r["pred"]
            probs = localize.classify(nets["candidate"],clean,quad)[i]
            rows.append(dict(r,isolated=CLASSES[probs.argmax()],isolated_confidence=float(probs.max())))
    write_csv(OUT/"neighbors.csv",rows)
    print("Fixed after neighbor removal",sum(r["true"]==r["isolated"] for r in rows),"of",len(rows))


if __name__=="__main__":
    main()
