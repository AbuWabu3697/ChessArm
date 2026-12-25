# Overhead vision lab

Start in the Chess Arm Project directory. The original Mac environment is ready. On another machine merge the source archive with the simulation project and keep the existing Stockfish setup. Use Python 3.12 and run the following commands in that environment.

```sh
python -m pip install -r vision/requirements.txt -e './checkmate-arm-starter[dev]'
chmod +x sim
./sim dataset --out vision/data/boards --count 1000 --jobs 3 --seed 42
./sim audit
./sim baseline
./sim test
```

If you have the prebuilt data archive, extract it at the project root and skip generation. The dataset and training commands deliberately require new output folders. For a second small experiment use the following commands.

```sh
./sim dataset --count 50 --seed 99 --out vision/data/practice
./sim audit vision/data/practice
./sim baseline --root vision/data/practice --out vision/models/practice
```

## How it works

- camera.py supplies RGB frames as unsigned byte arrays in height, width, channel order. SimCamera uses a MuJoCo model and data. The default CPU renderer traces the scene meshes with Embree. The native renderer is optional and requires a working graphics context. OpenCVCamera takes a camera number or video path. Close a camera when done.
- generate_dataset.py samples legal games with random moves. These positions are deliberately varied and do not represent the distribution of competitive play. A game belongs to one split. Duplicate piece layouts are rejected. The arm is at home. No joints are stepped during capture. Absent pieces are excluded from rendering.
- randomization.py varies camera pose and field of view, lighting, palette, procedural texture, piece colors, yaw, placement up to 3 mm per axis, exposure, white balance, noise and blur. Geometry is the custom chess set. The generated RGB appearance differs from physical cameras and native MuJoCo rendering.
- Each labels.jsonl row contains a relative image path, game ID, ply, UCI move history, FEN, seed, appearance settings, camera world pose, square centers and corners. Corners run clockwise from the outside of a8 through h8, h1, a1. Coordinates are (x,y) in pixels from the upper left. Camera quaternions are wxyz. Piece XYZ is the base in metres, yaw is relative to the default facing in radians, pixels counts visible geometry before noise and blur.
- occupancy uses . / w / b. labels uses . or standard symbols with uppercase for White. The pieces dictionary only covers the playable squares. Spare queens outside the board are intentionally ignored.
- squares.py rectifies the board plane using supplied corners and slices 32 px crops in a1 to h8 order. Tall pieces can project across a boundary. These labels describe occupancy at the base.
- verify.py replays legal moves, checks both label sets, inspects every JPEG, confirms piece visibility and checks center projection, uniqueness and split isolation.
- baseline.py trains an Extra Trees classifier on RGB statistics, contrast and edges. It uses supplied corners and the training split only. Validation measures all 64 squares together as well as separately. The held-out test split is reserved for future model evaluation. Only load joblib files you trust.

## Inspect one example

```python
import json
from pathlib import Path
import numpy as np
from PIL import Image
from vision.squares import crops

root = Path("vision/data/boards")
with (root/"labels.jsonl").open() as labels:
    row = json.loads(next(labels))
rgb = np.asarray(Image.open(root/row["image"]))
tiles = crops(rgb, row["corners"])
print(row["image"], row["fen"])
print("e2", row["occupancy"]["e2"], row["labels"]["e2"], tiles[12].shape)
```

Live board localization is still needed. Replace the supplied corners with observed ones before evaluating a complete camera pipeline. Do not give a deployed classifier FEN or simulator piece positions.

## Run the saved classifier

On the prepared Mac, run `./sim inspect 0` to display predicted square colors and compare them with the labels for the first validation frame. The index ranges from 0 to 99. Use `open vision/data/boards/val/00800.jpg` to see that frame. The saved model is local. On another computer train it with `./sim baseline` before inspecting.
