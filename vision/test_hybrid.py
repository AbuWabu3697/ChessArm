import inspect
import pytest
import torch
import numpy as np
from .hybrid_train import Pixels,PieceCNN,predict
from .hybrid_eval import assist


@torch.inference_mode()
def test_pixel_interface():
    x=torch.randint(256,(4,32,32,3),dtype=torch.uint8)
    net=Pixels().eval()
    assert tuple(inspect.signature(net.forward).parameters)==("x",)
    assert not hasattr(net,"xy")
    with pytest.raises(TypeError):
        net(x,torch.arange(4))
    assert torch.equal(predict(net,x,torch.arange(4)),predict(net,x,torch.arange(4)+48))


@torch.inference_mode()
def test_initialization():
    torch.manual_seed(42)
    c=PieceCNN().eval()
    torch.manual_seed(42)
    d=Pixels().eval()
    x=torch.randint(256,(64,32,32,3),dtype=torch.uint8)
    c.xy.zero_()
    assert torch.allclose(c(x,torch.arange(64)),d(x),atol=1e-6)


def test_no_prior():
    assert assist(np.ones((64,13))/13,{"moves":[]})==("","")
