---
description: Fast correctness check (no benchmark)
---

    source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
    conda activate triton_gpu
    python tests/test_correctness.py

If any assert fails, stop and report which shape mismatched and by how much.
