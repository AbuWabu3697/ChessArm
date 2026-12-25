import chess
import numpy as np
from .camera import OpenCVCamera
from .generate_dataset import DatasetScene, positions
from .squares import crops


def test_splits():
    rows=list(positions(100,5))
    assert rows==list(positions(100,5))
    assert len({r['fen'].split()[0] for r in rows})==100
    splits=[{r['game'] for r in rows if r['split']==s} for s in ('train','val','test')]
    assert sum(map(len,splits))==len(set.union(*splits))


def test_order():
    grid=np.arange(64,dtype=np.uint8).reshape(8,8)[::-1]
    image=np.repeat(grid[:,:,None],3,axis=2)
    corners=np.float32([[0,0],[8,0],[8,8],[0,8]])-.5
    assert np.array_equal(crops(image,corners,1)[:,0,0,0],np.arange(64))


def test_scene_and_promoted_queen():
    scene=DatasetScene(256)
    record=dict(seed=19,fen=chess.STARTING_FEN)
    rgb=scene.render(record)
    assert scene.camera.read().shape==(256,256,3)
    assert rgb.dtype==np.uint8 and record["labels"]["e1"]=="K"
    assert np.array_equal(rgb,scene.render(record))
    two=dict(seed=45,fen="7k/8/8/8/8/8/3QQ3/K7 w - - 0 1")
    scene.render(two)
    assert two["pieces"]["e2"]["symbol"]=="Q"
    scene.camera.close()


def test_video_adapter(tmp_path):
    from PIL import Image
    import pytest
    path=tmp_path/"red.png"
    Image.new("RGB",(32,32),(255,0,0)).save(path)
    cam=OpenCVCamera(str(path))
    try:
        assert cam.read()[0,0].tolist()==[255,0,0]
        with pytest.raises(EOFError):
            cam.read()
    finally:
        cam.close()
