---
description: Activate triton_gpu env and run the benchmark harness
---

Run this exact sequence in bash:

    source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
    conda activate triton_gpu
    python bench.py
    python plot.py

Then read `results/benchmark.csv` and summarize the top 3 shapes by speedup_vs_torch.
