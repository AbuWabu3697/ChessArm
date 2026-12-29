import inspect
import cv2,numpy as np,torch,pytest
from .resolution import network,crops,BASE,NEW,OLD,spec,upscale
from .hybrid_train import predict
from .recognition import tiles


def test_alignment():
    # Affine ramps let us compare physical centers at both boundaries.
    y,x=np.indices((240,240))
    rgb=np.stack([x,y,x%2*255],2).astype("uint8")
    q=np.float32([[24,24],[216,24],[216,216],[24,216]])-.5
    a=crops(rgb,q)
    b=crops(rgb,q,64)
    assert np.array_equal(a,tiles(rgb,q))
    assert np.array_equal(crops(rgb,q,64,True),upscale(a))
    assert np.max(abs(b.reshape(64,32,2,32,2,3).mean((2,4))[:,:,:,:2]-a[:,:,:,:2]))<=.51
    assert not np.array_equal(b,upscale(a))
    for size in (32,64):
        edge=crops(rgb,q-24,size)
        assert not edge[56,0,0].any()
        assert edge.shape==(64,size,size,3)
    with pytest.raises(ValueError):crops(rgb,q,128)


@pytest.mark.parametrize("key",BASE+NEW)
def test_models(key):
    torch.set_num_threads(1)
    size,_,xy,_=spec(key)
    net=network(key).eval()
    if key in BASE and (OLD/f"{key}.pt").exists():
        net.load_state_dict(torch.load(OLD/f"{key}.pt",weights_only=True),strict=True)
    batch=torch.randint(256,(2,size,size,3),dtype=torch.uint8)
    assert predict(net,batch,torch.arange(2)).shape==(2,13)
    if not xy:
        assert list(inspect.signature(net.forward).parameters)==["x"]
        assert not hasattr(net,"xy")
        assert torch.equal(predict(net,batch,None),predict(net,batch,torch.tensor([39,20])))
    assert sum(t.numel() for t in net.parameters())==sum(t.numel() for t in network("H2" if xy else "H6").parameters())
