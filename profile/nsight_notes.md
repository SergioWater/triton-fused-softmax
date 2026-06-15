# Nsight Profiling Notes – Triton Fused Softmax

Template for recording observations after running `profile/run_profile.sh`.
Fill in the measured values from Nsight Compute and Nsight Systems.

---

## Hardware

| Field | Value |
|---|---|
| GPU | NVIDIA RTX 3070 Ti (GA104, Ampere) |
| Compute Capability | 8.6 |
| Streaming Multiprocessors | 48 |
| Peak DRAM Bandwidth | 608 GB/s |
| VRAM | 8 GB GDDR6X |
| CUDA Version | 12.x |
| Driver Version | _(fill in)_ |

---

## How to Run

```bash
cd /path/to/triton-fused-softmax
conda activate triton_gpu
bash profile/run_profile.sh
```

Reports are written to `profile/reports/`:

| File | Tool | How to open |
|---|---|---|
| `softmax_nsys.nsys-rep` | Nsight Systems | `nsys-ui` GUI |
| `softmax_ncu.ncu-rep` | Nsight Compute | `ncu-ui` GUI |
| `softmax_metrics.csv` | ncu --csv | any spreadsheet |

---

## Metrics Table – 4096 × 4096, float32

Fill in from `profile/reports/softmax_metrics.csv` and the Nsight Compute GUI.

| Metric | PyTorch (torch.softmax) | Triton (baseline) | Triton (tuned) |
|---|---|---|---|
| Kernel duration (µs) | | | |
| Achieved occupancy (% of peak) | | | |
| DRAM read bandwidth (GB/s) | | | |
| L1 global load sectors | | | |
| Warp issue rate (warps/cycle) | | | |
| L2 hit rate (%) | | | |
| Roofline – bound by | | | |

> **Metric definitions**
>
> * **Achieved occupancy** – `sm__warps_active.avg.pct_of_peak_sustained_active`.
>   Values below ~50 % may indicate register pressure or insufficient work.
> * **DRAM bandwidth** – `dram__bytes_read.sum.per_second`.
>   Compare against peak 608 GB/s; near-peak means bandwidth-bound.
> * **L1 global load sectors** – `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`.
>   Lower is better; high values indicate many uncached DRAM transactions.
> * **Warp issue rate** – `smsp__warps_eligible.avg.per_cycle_active`.
>   Approaches 1.0 when the SM is kept busy; stalls drag this down.
> * **L2 hit rate** – `lts__t_sector_hit_rate.pct`.
>   Softmax typically has low L2 reuse (each element read once), so expect <20 %.

---

## What This Tells Me

Answer these questions based on the measured metrics above.

**1. Is the kernel bandwidth-bound or compute-bound?**

> _(E.g.: "DRAM bandwidth was 580/608 GB/s = 95 % of peak, so the Triton kernel
> is almost fully bandwidth-bound. There is little room to improve latency by
> changing the arithmetic.")_

---

**2. Is occupancy the bottleneck?**

> _(E.g.: "Achieved occupancy is 62 %. With BLOCK_SIZE=4096 and num_warps=8,
> each thread block uses ~32 registers × 8 warps × 32 threads = 8192 registers,
> which limits residency to 6 blocks / SM on a GA104.  Reducing BLOCK_SIZE to
> 2048 might raise occupancy at the cost of extra masking overhead.")_

---

**3. What does the L2 hit rate indicate?**

> _(E.g.: "L2 hit rate of 8 % confirms that almost all traffic goes to DRAM.
> This is expected for softmax: each element is loaded exactly once.
> A higher hit rate would only appear for shapes that fit in the 4 MB L2.")_

---

**4. Stall reasons (from the Nsight Compute Source view)**

> _(List the top 1–2 stall reasons reported under Warp State Statistics.
> Common ones for memory-bound kernels: "Long Scoreboard" (waiting for
> DRAM), "MIO Throttle" (memory instruction queue full).)_

---

**5. One tuning idea**

> _(E.g.: "Experiment with num_stages=3 to overlap memory loads for the
> next row with the arithmetic for the current row.  The tune.py results
> show the best config for each shape — compare those with the baseline
> kernel's num_stages=2 to quantify the benefit.")_

---

## Nsight Systems Timeline Observations

After opening `softmax_nsys.nsys-rep` in the Nsight Systems GUI:

- **Kernel launch gaps**: _(Are there significant CPU-side gaps between kernel launches? This would indicate Python overhead or missing async launches.)_
- **CUDA stream**: _(Is work correctly issued to a single default stream without unexpected synchronizations?)_
- **Warmup vs. steady state**: _(Does kernel duration decrease after the first few calls as the JIT cache warms up?)_

---

## Tuning Log

| Date | Change | Triton GB/s | Notes |
|---|---|---|---|
| _(date)_ | Baseline (kernel.py defaults) | _(fill in)_ | |
| _(date)_ | Autotune (tune.py best config) | _(fill in)_ | best_block=?, warps=?, stages=? |

---

## References

- [Triton fused softmax tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
- [Nsight Compute User Guide](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)
- [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- [GA104 Architecture Whitepaper](https://images.nvidia.com/akamai/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA104-GPU-architecture-whitepaper-v2.pdf)
