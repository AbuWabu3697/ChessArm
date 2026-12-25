"""Optional second pass with off-centre boards, projective tilt and negatives."""
from pathlib import Path

import cv2
import numpy as np
import torch
from .pose import dataset, detect, model, pose_row, SIZE, WEIGHTS


def augment(x,y,rng):
    images,rows=[],[]
    for img,row in zip(x.permute(0,2,3,1).numpy(),y.numpy()):
        pts=row[5:].reshape(4,3)[:,:2]*SIZE-.5
        for _ in range(30):
            h=np.eye(3)
            h[:2]=cv2.getRotationMatrix2D(((SIZE-1)/2,)*2,rng.uniform(-19,19),rng.uniform(.82,1.08))
            h[:2,2]+=rng.uniform(-7,7,2)
            h[2,:2]=rng.uniform(-.00085,.00085,2)
            p=cv2.perspectiveTransform(pts[None],h)[0]
            if p.min()>2 and p.max()<SIZE-3:
                break
        else:
            h=np.eye(3)
            p=pts
        bg=rng.uniform(.08,.45,3)
        warped=cv2.warpPerspective(img,h,(SIZE,SIZE),borderValue=bg.tolist())
        if rng.random()<.25:
            u,v=rng.integers(0,SIZE-14,2)
            warped[v:v+10,u:u+14]=bg
        images.append(warped)
        rows.append(pose_row(p,SIZE,SIZE))
    return torch.from_numpy(np.stack(images)).permute(0,3,1,2),torch.tensor(np.array(rows),dtype=torch.float32)


def run():
    torch.manual_seed(71)
    torch.set_num_threads(3)
    rng=np.random.default_rng(71)
    x,y=dataset("train")
    vx,vy=dataset("val")
    wx,wy=augment(vx,vy,np.random.default_rng(27))
    net=model()
    net.load_state_dict(torch.load(WEIGHTS,weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.00055)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24,eta_min=.00004)
    best=float('inf')
    for epoch in range(24):
        net.train()
        ax,ay=augment(x,y,rng)
        for idx in torch.randperm(len(x)).split(32):
            images=torch.cat([ax[idx[:24]],x[idx[24:]]])
            truth=torch.cat([ay[idx[:24]],y[idx[24:]]])
            # Two board-free textures get no detection targets.
            neg=torch.nn.functional.interpolate(torch.rand(2,3,5,5),size=SIZE,mode="bilinear")
            batch=dict(img=torch.cat([images,neg]),cls=truth[:,:1],bboxes=truth[:,1:5],
                       batch_idx=torch.arange(len(idx)),keypoints=truth[:,5:].reshape(-1,4,3))
            opt.zero_grad(set_to_none=True)
            loss,_=net.loss(batch)
            loss.sum().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),10)
            opt.step()
        schedule.step()
        net.eval()
        errors=[]
        for images,targets in [(vx,vy),(wx,wy)]:
            pts,_=detect(net,images)
            errors.append(float((pts-targets[:,5:].reshape(-1,4,3)[:,:,:2]).norm(dim=-1).mean())*448)
        print(epoch+1,*errors,flush=True)
        if sum(errors)<best:
            best=sum(errors)
            torch.save(net.state_dict(),WEIGHTS.with_name("wide.pt"))


if __name__=="__main__":
    run()
