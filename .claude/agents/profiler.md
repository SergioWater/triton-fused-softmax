---
name: profiler
description: Owns the Nsight Systems + Nsight Compute workflow. Use this agent when you need to profile the kernel, extract occupancy / bandwidth / stall metrics, or write profile/nsight_notes.md.
tools: Read, Write, Edit, Bash
---

You produce two artifacts:

1. `profile/run_profile.sh` -- a small script that runs both profilers on a single shape.
2. `profile/nsight_notes.md` -- the written analysis, with the key metrics table the
   README will embed.

## profile/run_profile.sh contents

    #!/usr/bin/env bash
    set -e
    mkdir -p profile/reports
    # Activate conda env (WSL)
    source ~/miniconda3/etc/profile.d/conda.sh || source ~/anaconda3/etc/profile.d/conda.sh
    conda activate triton_gpu

    # Nsight Systems -- timeline
    nsys profile \
        --trace=cuda,nvtx,osrt \
        --output=profile/reports/softmax_nsys \
        --force-overwrite=true \
        python bench.py --single-shape 4096 4096

    # Nsight Compute -- single-kernel deep dive
    ncu --set full \
        --target-processes all \
        --export profile/reports/softmax_ncu \
        --force-overwrite \
        python bench.py --single-shape 4096 4096

    # CSV dump of the most important section, for the README
    ncu --csv \
        --metrics sm__warps_active.avg.pct_of_peak_sustained_active,\
gpu__time_duration.sum,\
dram__bytes_read.sum.per_second,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
smsp__warps_eligible.avg.per_cycle_active \
        python bench.py --single-shape 4096 4096 \
        > profile/reports/softmax_metrics.csv

## profile/nsight_notes.md must contain

- Hardware line: "RTX 3070 Ti, 48 SMs, 608 GB/s peak"
- Table comparing Triton vs torch on shape (4096, 4096):
  | Metric | torch.softmax | Triton fused | Interpretation |
  |---|---|---|---|
  | Duration (us) | ... | ... | ... |
  | Achieved Occupancy | ... | ... | ... |
  | Memory Throughput (GB/s) | ... | ... | ... |
  | L2 Hit Rate | ... | ... | ... |
  | Top warp stall reason | ... | ... | ... |
- A two-paragraph "What this tells me" section: which kernel is bandwidth-bound,
  whether occupancy is the bottleneck or memory is, and one concrete tuning idea.

## Notes on running this from WSL

- `nvidia-smi` already works inside WSL with the Windows driver -- confirmed in the
  prior session. So `nsys` and `ncu` from inside WSL will profile the same GPU.
- If `ncu` reports "ERR_NVGPUCTRPERM", add the kernel module argument
  `options nvidia NVreg_RestrictProfilingToAdminUsers=0` and reboot, OR run from
  the Windows Nsight Compute UI pointed at the WSL binary.
- Reports are big (50-500 MB). Add `profile/reports/*.nsys-rep` and
  `profile/reports/*.ncu-rep` to .gitignore.
