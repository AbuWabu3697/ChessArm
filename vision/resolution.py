"""Matched native and interpolation-control crops and models."""
from pathlib import Path
import cv2, numpy as np
from torch import nn
from .hybrid_train import PieceCNN,Pixels
from .squares import transform

OUT=Path("results/resolution")
CACHE=Path("vision/data/resolution")
OLD=Path("results/hybrid")
BASE=["H2","H5","H3","H6"]
NEW=["R1","R4","I1","I2","R2","R3"]
MATCH=dict(R1="H2",R2="H5",R3="H3",R4="H6",I1="H2",I2="H6")
def spec(name):
    key=name.split("_")[0]
    base=MATCH.get(key,key)
    return (32 if key.startswith("H") else 64, key.startswith("I"),base in ("H2","H3"),2 if base in ("H2","H5") else 3)


def warp(rgb,quad,size):
    if size not in (32,64): raise ValueError(size)
    side=size*3//4
    h=transform(quad,side)
    h[:2]+=(size//8)*h[2]
    edge=8*side+size//4
    return cv2.warpPerspective(rgb,h,(edge,edge),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)


def extract(image,size):
    s=size*3//4
    return np.stack([image[y:y+size,x:x+size] for y in range(7*s,-1,-s) for x in range(0,8*s,s)])


def upscale(batch):
    return np.stack([cv2.resize(im,(64,64),interpolation=cv2.INTER_LINEAR) for im in batch])


def crops(rgb,quad,size=32,interpolate=False):
    if interpolate and size!=64:raise ValueError(size)
    side=32 if interpolate else size
    x=extract(warp(rgb,quad,side),side)
    return upscale(x) if interpolate else x


def network(name):
    size,_,xy,_=spec(name)
    net=PieceCNN() if xy else Pixels()
    # 4x4 -> 2x2 for H, 8x8 -> 2x2 for R and I. Unchanged at 32.
    net.features[-2]=nn.AvgPool2d(size//16)
    return net
