"""Score the locked benchmarks and generate the standalone report."""
import subprocess,sys,time
from .hybrid_data import OUT

if __name__=="__main__":
    for stage,key in (("regression","probe"),("final","finalSynthetic")):
        for _ in range(480):
            if (OUT/key/"frames.json").exists():break
            time.sleep(10)
        else: raise TimeoutError(key)
        subprocess.run([sys.executable,"-m","vision.hybrid_metrics",stage],check=True)
    subprocess.run([sys.executable,"-m","vision.hybrid_report"],check=True)
