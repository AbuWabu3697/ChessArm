"""Generate legal, game-disjoint chess images. Run python -m vision.generate_dataset."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys

import chess
import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .camera import SIM, SimCamera
from .randomization import PALETTES, sample, finish
sys.path.insert(0,str(SIM))
from scene import build, square_xy, BOARD_TOP, SQUARE, NEAR_EDGE
from arm import HOME, OPEN
from checkmate.perceive import expected

Z = BOARD_TOP + .0006
CORNERS = [[NEAR_EDGE+r*SQUARE, f*SQUARE, Z] for r,f in [(8,4),(8,-4),(0,-4),(0,4)]]
CENTERS = [[*square_xy(s), Z] for s in chess.SQUARES]


def positions(count, seed):
    """Sample up to ten positions per game, de-duplicating even across splits."""
    rng = random.Random(seed)
    seen = set()
    game = 0
    for split, remaining in zip(("train","val","test"),(count-2*(count//10),count//10,count//10)):
        while remaining:
            game += 1
            board = chess.Board()
            targets = set(rng.sample(range(5,121), min(remaining,10)))
            for ply in range(1,max(targets)+1):
                if board.is_game_over():
                    break
                move = rng.choice(list(board.legal_moves))
                board.push(move)
                if ply not in targets or board.board_fen() in seen:
                    continue
                seen.add(board.board_fen())
                yield dict(split=split, game=game, ply=ply, fen=board.fen(),
                           moves=[m.uci() for m in board.move_stack], seed=rng.getrandbits(32))
                remaining -= 1


class DatasetScene:
    def __init__(self, size, board=None):
        self.m, self.d, self.names = build(board)
        self.camera = SimCamera(self.m,self.d,size=size)
        self.parts = self.camera.renderer.parts
        self.home = self.m.camera("overhead").pos.copy()
        self.rotation = Rotation.from_matrix([[0,1,0],[-1,0,0],[0,0,1]])
        self.pool = defaultdict(list)
        self.symbols = {}
        for place, name in self.names.items():
            if place.startswith("spare:"):
                continue
            self.pool[name[0]].append(name)
            self.symbols[self.m.body(name).id] = name[0]
        self.tiles = {}
        for i in range(self.m.ngeom):
            if self.m.geom_bodyid[i] == 0 and np.allclose(self.m.geom_size[i,:2],SQUARE/2):
                s = int(np.argmin(np.linalg.norm(np.array(CENTERS)[:,:2]-self.m.geom_pos[i,:2],axis=1)))
                self.tiles[i] = (chess.square_rank(s)+chess.square_file(s))%2
        assert len(self.tiles)==64

    def render(self, record):
        b = chess.Board(record["fen"])
        inventory = {k:list(v) for k,v in self.pool.items()}
        counts = Counter(p.symbol() for p in b.piece_map().values())
        # Promotions can require more than the starting set of one piece type.
        if any(len(inventory.get(k,[])) < n for k,n in counts.items()):
            return DatasetScene(self.camera.size,b).render(record)
        rng = np.random.default_rng(record["seed"])
        style = sample(rng)
        cam = self.m.camera("overhead")
        cam.pos[:] = self.home + style["camera_offset"]
        cam.quat[:] = np.roll((self.rotation*Rotation.from_euler("xyz",style["rotation"],degrees=True)).as_quat(),1)
        cam.fovy[0] = style["fovy"]
        self.d.qpos[:6] = np.r_[HOME,OPEN]
        active, pieces = {}, {}
        for sq, p in b.piece_map().items():
            name = inventory[p.symbol()].pop()
            body = self.m.body(name)
            q = self.d.joint(body.jntadr[0]).qpos
            yaw = rng.uniform(-np.pi,np.pi)
            # Draw even for paired experiments so yaw and sensor noise stay identical.
            delta = rng.uniform(-.003,.003,2)
            if "offset_mm" in record:
                right, up = record["offset_mm"][chess.square_name(sq)]
                delta = np.array([up, -right]) / 1000
            q[:3] = [*(square_xy(sq)+delta),Z]
            q[3:] = [np.cos(yaw/2),0,0,np.sin(yaw/2)]
            key = chess.square_name(sq)
            active[body.id] = key
            pieces[key] = dict(symbol=p.symbol(),xyz=q[:3].tolist(),yaw_offset_rad=yaw)
        # Optional post-test counterfactual. Hide neighbors after all random
        # draws, retaining the same camera, piece poses and noise sequence.
        for body_id, key in list(active.items()):
            if key in record.get("omit_neighbors", ()):
                del active[body_id]
                del pieces[key]
        # Kinematics only. No dynamic stepping or synthetic grasp labels.
        mujoco.mj_fwdPosition(self.m,self.d)
        # Free bodies not in this position must cast neither shadows nor labels.
        parts, colors = [], []
        for part in self.parts:
            i = part[0]
            body_id = self.m.geom_bodyid[i]
            if body_id in self.symbols and body_id not in active:
                continue
            color = part[-1]
            if i in self.tiles:
                color = PALETTES[style["palette"]][1-self.tiles[i]]
            elif body_id in active and self.m.geom_dataid[i] != self.m.mesh("finial").id:
                color = style["white" if self.symbols[body_id].isupper() else "black"]
            parts.append(part)
            colors.append(color)
        renderer = self.camera.renderer
        renderer.parts = parts
        renderer.colors = np.array(colors+[[.19,.255,.32]],'f')
        renderer.update_scene(self.d,"overhead")
        image, ids = renderer.render(light_direction=style["light"],grain=style["grain"],return_ids=True)
        if "mask_path" in record:
            # Evaluation diagnostics only. Zero for background, 1..64 for pieces.
            lookup = np.zeros(self.m.nbody, dtype=np.uint8)
            for body, key in active.items():
                lookup[body] = chess.parse_square(key) + 1
            mask = np.where(ids >= 0, lookup[self.m.geom_bodyid[ids]], 0)
            Image.fromarray(mask).save(record.pop("mask_path"))
        pixels = np.bincount(self.m.geom_bodyid[ids[ids>=0]], minlength=self.m.nbody)
        for body, key in active.items():
            pieces[key]["pixels"] = int(pixels[body])
            if pixels[body] == 0:
                raise ValueError(f"Hidden piece at {key}")
        corners = self.camera.project(CORNERS)
        if corners.min()<0 or corners.max()>=self.camera.size:
            raise ValueError("Board outside frame")
        centers = self.camera.project(CENTERS)
        labels = {s:pieces.get(s,{}).get("symbol",".") for s in chess.SQUARE_NAMES}
        record.update(style=style, occupancy=expected(b), labels=labels, pieces=pieces,
                      corners=corners.round(3).tolist(),centers=dict(zip(chess.SQUARE_NAMES,centers.round(3).tolist())),
                      camera_xyz=cam.pos.tolist(),camera_quat_wxyz=cam.quat.tolist())
        return finish(image,style,rng)


def init(size):
    global scene
    scene = DatasetScene(size)


def save(job):
    root,index,record = job
    image = scene.render(record)
    path = f"{record['split']}/{index:05}.jpg"
    Image.fromarray(image).save(root/path, quality=95, subsampling=0)
    return dict(record,image=path)


def generate(root,count,seed,size,jobs):
    if count<1 or jobs<1 or size<256:
        raise ValueError("Use positive count/jobs and size >=256")
    root.mkdir(parents=True,exist_ok=False)
    for split in ("train","val","test"):
        (root/split).mkdir()
    work = [(root,i,r) for i,r in enumerate(positions(count,seed))]
    with ProcessPoolExecutor(jobs,initializer=init,initargs=(size,)) as pool, (root/"labels.jsonl").open("w") as out:
        for i, row in enumerate(pool.map(save,work),1):
            print(json.dumps(row,separators=(",",":")),file=out)
            if i%50==0 or i==count:
                print(i,"images",flush=True)
    (root/"config.json").write_text(json.dumps(dict(count=count,seed=seed,size=size,
        renderer="MuJoCo geometry + Embree",corners="a8 h8 h1 a1 outer corners"),indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("vision/data/boards"))
    p.add_argument("--count",type=int,default=1000)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--size",type=int,default=448)
    p.add_argument("--jobs",type=int,default=2)
    args=p.parse_args()
    generate(args.out,args.count,args.seed,args.size,args.jobs)
