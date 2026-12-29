# ChessArm study snapshots

Start with the [resolution report](resolution/ChessArm-Resolution.html). Open the HTML files in a browser from a local clone. Each study folder contains the recorded results and experimental PyTorch checkpoints. The simulation continues to use the weights in [vision/models](../vision/models).

The [resolution summaries](resolution/seeds.csv) average seeds 42, 43 and 44. In [paired comparisons](resolution/paired_seeds.csv), differences are fractions. Multiply by 100 for percentage points. Each interval resamples games while holding the three trained seeds fixed. The [runtime measurements](resolution/bench.csv) are milliseconds on CPU. R3 was selected before scoring the new legal and synthetic boards.

## Reproduce the studies

Use a fresh clone and follow the [setup instructions](../README.md#quick-start). Run the guides in order with the project root as the working directory.

1. [Displacement](../vision/DISPLACEMENT.md)
2. [Position bias](../vision/BIAS.md)
3. [Hybrid sampling](../vision/HYBRID.md)
4. [Resolution](../vision/RESOLUTION.md)

The scripts generate working files under `results/` and `vision/data/`. The snapshots here are separate so a rerun cannot overwrite them. The [original drop trials](../results/drop_trials_42.csv) are included. Generate the later renders, tile caches, complete manifests, raw prediction tensors and per-error crops using the guides. The Experiment 4 analysis also runs `python -m vision.resolution_paired` after scoring. Its narrative in [interpretation.html](resolution/interpretation.html) describes the archived run only.

For a quick checkpoint check without rerendering, run this from the project root.

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
import torch
from vision.resolution import network

net = network("R3")
net.load_state_dict(torch.load(Path("studies/resolution/R3.pt"), map_location="cpu", weights_only=True))
net.eval()
print(sum(p.numel() for p in net.parameters()))  # 107501
PY
```

Load experimental weights with the matching architecture. The 64-pixel models use different final pooling from the gameplay classifier. A successful weight load alone does not verify preprocessing or gameplay compatibility.
