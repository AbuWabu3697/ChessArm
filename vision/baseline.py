"""Diagnostic only: predict occupancy from RGB using supplied board corners."""
import argparse
from pathlib import Path
import json
import chess
import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix
from .squares import crops

CLASSES = [".","w","b"]


def features(rgb, corners):
    """Local shape, brightness and contrast with the same shade of tile."""
    tiles = crops(rgb,corners).astype(np.float32) / 255
    light = tiles.mean(-1)
    parity = np.array([(i+i//8)%2 for i in range(64)])
    refs = np.stack([np.median(tiles[parity==c,2:30,2:30],axis=(0,1,2)) for c in (0,1)])
    delta = tiles - refs[parity,None,None,:]
    edge = np.hypot(*np.gradient(light,axis=(1,2)))
    columns = []
    for field in [light,delta.mean(-1),edge]:
        blocks = field.reshape(64,4,8,4,8)
        columns += [blocks.mean((2,4)).reshape(64,-1), blocks.std((2,4)).reshape(64,-1)]
        for margin in [2,8]:
            core = field[:,margin:-margin,margin:-margin].reshape(64,-1)
            columns.extend([func(core,axis=1)[:,None] for func in (np.min,np.max,np.std,np.mean)])
    columns.extend([delta[:,6:26,6:26].mean((1,2)),delta[:,6:26,6:26].std((1,2))])
    return np.hstack(columns)


def predict(model, rgb, corners):
    return dict(zip(chess.SQUARE_NAMES,model.predict(features(rgb,corners)).tolist()))


def fit(root, output):
    data = {"train":[], "val":[]}
    with (root/"labels.jsonl").open() as rows:
        for line in rows:
            r=json.loads(line)
            if r['split'] not in data:
                continue
            with Image.open(root/r["image"]) as img:
                x=features(np.asarray(img),r["corners"])
            y=[r["occupancy"][sq] for sq in chess.SQUARE_NAMES]
            data[r["split"]].append((x,y))
    if not all(data.values()):
        raise ValueError("Need both train and val images")
    def arrays(split):
        x,y=zip(*data[split])
        return np.vstack(x),np.array(y).ravel()
    x,y=arrays("train")
    model=ExtraTreesClassifier(n_estimators=48,min_samples_leaf=2,n_jobs=2,
                               class_weight="balanced",random_state=42)
    model.fit(x,y)
    x,y=arrays("val")
    pred=model.predict(x)
    good=(pred==y).reshape(-1,64)
    metrics=dict(validation_images=len(good),correct_squares=int(good.sum()),
                 square_accuracy=float(good.mean()),perfect_boards=int(good.all(1).sum()),
                 order=CLASSES,actual_rows_predicted_columns=confusion_matrix(y,pred,labels=CLASSES).tolist())
    output.mkdir(parents=True,exist_ok=False)
    joblib.dump(model,output/"occupancy.joblib",compress=3)
    (output/"validation.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("vision/data/boards"))
    p.add_argument("--out",type=Path,default=Path("vision/models/baseline"))
    args=p.parse_args()
    if not (args.root/"config.json").exists():
        p.error("Wait for dataset generation to finish")
    fit(args.root,args.out)
