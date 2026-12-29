"""Deterministic unit checks for the position-bias experiment."""
import chess
import numpy as np
import torch

from .bias_train import VisualOnly, PieceCNN
from .bias_data import layouts
from .bias_audit import CL
from .bias_eval import counterfactual,assist


def test_layout_counts():
    histogram=np.zeros((13,64),int)
    for layout in layouts(50,23102):
        for i,c in layout.items():
            histogram[CL.index(c),i]+=1
    assert np.all(histogram[1:]==100)


@torch.inference_mode()
def test_visual_only():
    torch.manual_seed(42)
    c=PieceCNN().eval()
    torch.manual_seed(42)
    d=VisualOnly().eval()
    x=torch.randint(0,256,(64,32,32,3),dtype=torch.uint8)
    index=torch.arange(64)
    assert torch.equal(d(x,index),d(x,index.flip(0)))
    p=c(x,index).softmax(1).numpy()
    cf=counterfactual(c,x.numpy(),p,np.arange(64))
    assert np.allclose(cf[:,17],c(x,index*0+17).softmax(1).numpy(),atol=1e-5)
    c.xy.zero_()
    assert torch.allclose(c(x,index),d(x),atol=1e-6)


def test_assisted_separate():
    b=chess.Board()
    b.push_uci("e2e4")
    probs=np.eye(13)[[CL.index(p.symbol()) if (p:=b.piece_at(i)) else 0 for i in chess.SQUARES]]
    assert assist(probs,{"moves":[]})==("","")
    assert assist(probs,{"moves":["e2e4"]})==("e2e4","e2e4")
    probs[chess.E4]=np.ones(13)/13
    assert assist(probs,{"moves":["e2e4"]})==("e2e4","")
