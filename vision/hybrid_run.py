"""Continue once the six primary jobs finish. Freeze selection before final inference."""
import subprocess,sys,time,json
from concurrent.futures import ProcessPoolExecutor
from .hybrid_train import train,OUT


def run(phase):
    subprocess.run([sys.executable,"-m","vision.hybrid_eval",phase],check=True)


if __name__=="__main__":
    for _ in range(360):
        if all((OUT/f"H{i}.done").exists() for i in range(1,7)): break
        time.sleep(10)
    else: raise TimeoutError("Primary jobs")
    run("validate")
    n=int(json.loads((OUT/"selection.json").read_text())["selected"][1])
    with ProcessPoolExecutor(2) as pool:
        jobs=[pool.submit(train,n,seed) for seed in (43,44)]
        for job in jobs:job.result()
    run("regression")
    run("final")
