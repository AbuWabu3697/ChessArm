"""CPU benchmarks, run after training jobs have exited."""
import json,resource,time,platform
import cv2,numpy as np,torch
from .resolution_eval import PRIMARY,OUT,source,model,checkpoint,predict,localize,write
from .resolution import spec,warp,extract,upscale


@torch.inference_mode()
def bench():
    cv2.setNumThreads(1)
    detector=localize.load()[0]
    torch.set_num_threads(2)
    nets={n:model(n) for n in PRIMARY}
    frames=[cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB) for p,r in source("newLegal")]
    idx=torch.arange(64)
    rows=[]
    timer=time.perf_counter_ns
    for i in range(-12,200):
        rgb=frames[i]
        for n in np.roll(PRIMARY,i):
            size,interp,_,_=spec(n)
            side=32 if interp else size
            net=nets[n]
            start=timer()
            try:q,_=localize.refine(rgb,localize.corners(detector,rgb))
            except localize.BoardUncertain:continue
            t=timer()
            board=warp(rgb,q,side)
            u=timer()
            batch=extract(board,side)
            batch=torch.from_numpy(upscale(batch) if interp else batch)
            v=timer()
            predict(net,batch,idx).softmax(1)
            w=timer()
            predict(net,batch[:1],idx[:1]).softmax(1)
            z=timer()
            if i>=0:rows.append(dict(model=n,frame=i,pose=(t-start)/1e6,warp=(u-t)/1e6,crop=(v-u)/1e6,batch=(w-v)/1e6,
                                     pipeline=(w-start)/1e6,single=(z-w)/1e6))
    write(OUT/"timings.csv",rows)
    summary=[]
    for n,net in nets.items():
        size,_,xy,_=spec(n)
        h=size//2
        macs=(258 if xy else 256)*96+96*13
        for layer in net.features:
            if isinstance(layer,torch.nn.Conv2d):
                h//=layer.stride[0]
                macs+=9*h*h*layer.in_channels*layer.out_channels
        sel=[r for r in rows if r["model"]==n]
        q={f"{k}_{p}":np.percentile([r[k] for r in sel],p) for k in list(rows[0])[2:] for p in (50,95,99)}
        summary.append(dict(model=n,frames=len(sel),params=sum(p.numel() for p in net.parameters()),macs=macs,
                            bytes=checkpoint(n).stat().st_size,**q))
    write(OUT/"bench.csv",summary)
    (OUT/"hardware.json").write_text(json.dumps(dict(platform=platform.platform(),architecture=platform.machine(),
        torch=torch.__version__,threads=torch.get_num_threads(),rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


if __name__=="__main__":bench()
