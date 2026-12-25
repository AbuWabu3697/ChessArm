"""RGB-only camera boundary. Dataset annotation stays outside the read() API."""
from pathlib import Path
import sys
from typing import Protocol

import numpy as np

SIM = Path(__file__).resolve().parents[1] / "chess-sim"


class Camera(Protocol):
    def read(self) -> np.ndarray: ...
    def close(self) -> None: ...


class OpenCVCamera:
    """Open a device only when explicitly constructed, or read a video file."""
    def __init__(self, source):
        import cv2
        self.stream = cv2.VideoCapture(source)
        if not self.stream.isOpened():
            self.close()
            raise OSError(f"Cannot open {source!r}")

    def read(self):
        ok, bgr = self.stream.read()
        if not ok:
            raise EOFError("No frame received")
        return bgr[:,:,::-1].copy()

    def close(self):
        self.stream.release()


class SimCamera:
    """Render a live MuJoCo data object using headless Embree or native OpenGL."""
    def __init__(self, model, data, name="overhead", size=448, backend="cpu"):
        self.model, self.data, self.name, self.size = model, data, name, size
        self.backend = backend
        if backend == "cpu":
            if str(SIM) not in sys.path:
                sys.path.insert(0,str(SIM))
            from cpu_preview import Preview
            self.renderer = Preview(model, size, size)
        elif backend == "native":
            import mujoco
            self.renderer = mujoco.Renderer(model, size, size)
        else:
            raise ValueError(backend)

    def read(self):
        self.renderer.update_scene(self.data, self.name)
        return self.renderer.render()

    def project(self, xyz):
        """Return pixel-centre coordinates, with (0,0) at top left."""
        camera = self.data.camera(self.name)
        relative = (np.asarray(xyz)-camera.xpos) @ camera.xmat.reshape(3,3)
        if np.any(relative[...,2] >= 0):
            raise ValueError("Point behind camera")
        f = self.size / (2*np.tan(np.radians(self.model.camera(self.name).fovy[0])/2))
        return (self.size-1)/2 + relative[...,:2]*[-f,f]/relative[...,2:3]

    def close(self):
        self.renderer.close()
