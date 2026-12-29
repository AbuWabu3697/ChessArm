import gzip,hashlib,json
import cv2,numpy as np
from .resolution import CACHE,OUT,OLD,crops,upscale,transform
from .recognition import tiles


def coverage(quad):
    grid=np.float32([[(i%9-.5,i//9-.5) for i in range(81)]])
    xy=cv2.perspectiveTransform(grid,np.linalg.inv(transform(quad,1))).reshape(9,9,2)
    dx=np.linalg.norm(np.diff(xy,axis=1),axis=2)
    dy=np.linalg.norm(np.diff(xy,axis=0),axis=2)
    return (dx[:-1]+dx[1:]+dy[:,:-1]+dy[:,1:])/4


def main():
    CACHE.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    paths=json.loads((OLD/"paths.json").read_text())
    pos,imgs,seeds,refs={},{},{},{}
    with gzip.open(OLD/"manifest.jsonl.gz","rt") as f:
        for r in map(json.loads,f):
            part=r["partition"]
            for attr,mapping in [(r["fen"].split()[0],pos),(r["sha256"],imgs),(r.get("seed"),seeds)]:
                if attr is not None:assert mapping.setdefault(attr,part)==part
            refs[r["path"]]=(r["sha256"],r.get("corners"),part)
    small=np.load("vision/data/hybrid/tiles.npy",mmap_mode="r")
    idx=np.load("vision/data/hybrid/val.npy")[:,0]
    train=set(np.load(OLD/"empties.npy").ravel()//64)
    for pair in (2,3):
        with gzip.open(OLD/f"pair{pair}.csv.gz","rt") as f:
            ids=np.loadtxt(f,delimiter=",",skiprows=1,usecols=0,dtype=int)
            assert len(set(ids))==76800
            train.update(ids//64)
    assert not train.intersection(idx//64)
    used=sorted(train.union(idx//64))
    reuse=all((CACHE/f"{mode}.npy").exists() for mode in ("native","interp"))
    arrays=[np.lib.format.open_memmap(CACHE/f"{mode}.npy",mode="r" if reuse else "w+",dtype="uint8",shape=(int(max(used))+1,64,64,64,3)) for mode in ("native","interp")]
    sizes=[]
    for j,i in enumerate(used):
        path=paths[i]
        digest,quad,part=refs[path]
        assert part==("train" if i in train else "val")
        with open(path,"rb") as f: assert hashlib.sha256(f.read()).hexdigest()==digest
        rgb=cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB)
        assert rgb.shape==(448,448,3)
        sizes.append(coverage(quad))
        x=crops(rgb,quad)
        assert np.array_equal(x,small[i]) and np.array_equal(x,tiles(rgb,quad))
        for arr,batch in zip(arrays,(crops(rgb,quad,64),upscale(x))):
            if reuse:assert np.array_equal(arr[i],batch)
            else:arr[i]=batch
        if j%500==0:print(j,flush=True)
    for a in arrays:a.flush()
    s=np.array(sizes)
    report=dict(boards=len(s),train=len(train),layouts=len(pos),images=len(imgs),quantiles=np.percentile(s,[0,5,50,95,100]).tolist(),
                near=s.max((1,2)).mean(),far=s.min((1,2)).mean(),top=s[:,0].mean(),bottom=s[:,-1].mean(),example=refs[paths[0]][1])
    (OUT/"audit.json").write_text(json.dumps(report,indent=2,default=float))
    print(report)


if __name__=="__main__":main()
