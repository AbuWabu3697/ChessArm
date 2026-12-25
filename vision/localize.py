"""Markerless board localization and inference. No annotations needed here."""
import cv2
import numpy as np
import torch
from . import pose, recognition
from .squares import transform

class BoardUncertain(ValueError):
    """Unreliable frame. Do not commit a chess move."""


def check_quad(p,width,height):
    if (p.shape!=(4,2) or not np.isfinite(p).all() or not cv2.isContourConvex(p)
            or cv2.contourArea(p,oriented=True)<.08*width*height
            or np.any(p<0) or np.any(p>=[width,height])):
        raise BoardUncertain("Invalid board footprint")


def refine(rgb, initial):
    """Fit the 7x7 internal lattice. Ignore intersections under pieces or shadows."""
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    height,width=gray.shape
    p=np.float32(initial)
    check_quad(p,width,height)
    target=np.float32([[0,0],[256,0],[256,256],[0,256]])-.5
    for radius,limit in [(15,.62),(5,.7)]:
        h=transform(p)
        view=cv2.warpPerspective(gray,h,(256,256))
        # Bright top left, dark top right. Reverse the sign on alternate cells.
        pattern=np.r_[np.ones(7),-np.ones(7)]
        response=cv2.matchTemplate(view,np.float32(np.outer(pattern,pattern)*95+125).astype('uint8'),
                                   cv2.TM_CCOEFF_NORMED)
        found,ideal=[],[]
        for y in range(1,8):
            for x in range(1,8):
                u,v=32*x-7,32*y-7
                patch=response[v-radius:v+radius+1,u-radius:u+radius+1]*((-1)**(x+y))
                j,i=np.unravel_index(patch.argmax(),patch.shape)
                if patch[j,i]<limit:
                    continue
                found.append([32*x-.5+i-radius,32*y-.5+j-radius])
                ideal.append([32*x-.5,32*y-.5])
        if len(found)<12:
            raise BoardUncertain("Too few checkerboard intersections")
        raw=cv2.perspectiveTransform(np.float32(found)[None],np.linalg.inv(h))[0]
        if radius==5:
            cv2.cornerSubPix(gray,raw,(4,4),(-1,-1),
                             (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.01))
        mapping,inliers=cv2.findHomography(np.float32(ideal),raw,cv2.RANSAC,2.0)
        if mapping is None or inliers.sum()<12:
            raise BoardUncertain("Grid inconsistent")
        support=np.float32(ideal)[inliers.ravel()>0]
        if cv2.contourArea(cv2.convexHull(support))<12000:
            raise BoardUncertain("Grid support too localized")
        p=cv2.perspectiveTransform(target[None],mapping)[0]
        check_quad(p,width,height)
    return p,int(inliers.sum())


def load(wide=False):
    torch.set_num_threads(3)
    detector=pose.model()
    classifier=recognition.PieceCNN()
    for net,path in [(detector,pose.WEIGHTS.with_name("wide.pt") if wide else pose.WEIGHTS),(classifier,recognition.WEIGHTS)]:
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        net.eval()
    return detector,classifier


@torch.inference_mode()
def corners(net,rgb):
    x=torch.from_numpy(pose.resize(rgb)).permute(2,0,1)[None].float()/255
    coords,score=pose.detect(net,x)
    if score.item()<.3:
        raise BoardUncertain("Low detection score")
    return coords[0].numpy()*np.float32(rgb.shape[:2][::-1])-.5


@torch.inference_mode()
def classify(net,rgb,quad):
    batch=torch.from_numpy(recognition.tiles(rgb,quad))
    return net(batch,torch.arange(64)).softmax(1).numpy()


def recognize(models,rgb,rotate=0):
    """rotate is the number of 90-degree CCW turns needed to put White below."""
    rgb=np.ascontiguousarray(np.rot90(rgb,rotate))
    raw=corners(models[0],rgb)
    p,n=refine(rgb,raw)
    probs=classify(models[1],rgb,p)
    return raw,p,n,probs
