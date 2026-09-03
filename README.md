# Triton Fused Softmax

A row-wise fused softmax kernel in Triton, with correctness tests, PyTorch and
naive baselines, autotuning, and an Nsight profiling workflow.

The kernel and launcher begin from Triton's official fused-softmax tutorial.
This repository extends that baseline with multi-shape validation, benchmark
automation, a correctness-preserving tuning path, result plotting, and
profiling scripts. See [Attribution](#attribution).

## What the project demonstrates

Softmax is a useful example of kernel fusion. A naive implementation launches
separate kernels for max, subtraction, exponentiation, sum, and division,
materializing intermediate values in device memory. A fused implementation
keeps a row's intermediate values on chip and writes only the final output.

Under that simplified traffic model, fusion reduces element-wise DRAM traffic
from roughly eight matrix-sized reads/writes to two: about a 4x theoretical
reduction. That is a data-movement estimate, not a claim of 4x speedup over
PyTorch, whose implementation is already optimized.

The implementation includes:

- masked loads and stores for non-power-of-two widths;
- a persistent-program launch grid based on device occupancy;
- correctness checks against `torch.softmax` across seven shapes;
- benchmarks against PyTorch and an intentionally naive multi-pass baseline;
- autotuning of `num_warps` and pipeline stages; and
- Nsight Systems and Nsight Compute scripts.

## Correctness invariant

`BLOCK_SIZE` must be at least `n_cols`. Both launchers therefore use:

```python
BLOCK_SIZE = triton.next_power_of_2(n_cols)
```

The tuned kernel never searches smaller block sizes. It tunes execution
parameters only, and `tune.py` validates each selected configuration against
PyTorch before recording a timing. This matters for widths such as 8,192,
12,288, and 12,800, where a smaller block would silently leave columns
unprocessed.

## Repository layout

| Path | Purpose |
|---|---|
| `kernel.py` | Baseline fused kernel and occupancy-aware launcher |
| `tests/test_correctness.py` | Baseline and tuned comparisons with PyTorch |
| `bench.py` | Triton, PyTorch, and naive multi-shape benchmark |
| `tune.py` | Nine-config warp/stage tuning sweep |
| `plot.py` | Charts generated from benchmark CSV files |
| `profile/run_profile.sh` | Nsight Systems and Compute commands |
| `profile/nsight_notes.md` | Template for recording profiling evidence |

Generated benchmark files and profiler reports are ignored by Git so results
cannot be mistaken for portable measurements.

## Environment

The project was developed for an NVIDIA RTX 3070 Ti under WSL2/Ubuntu with
Python 3.12, CUDA 12.x, PyTorch, and Triton. Exact performance depends on the
GPU, clocks, software versions, and background load.

Install dependencies in a clean environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Triton requires a supported GPU environment. Verify that PyTorch can see CUDA
before running the project:

```bash
python -c "import torch; print(torch.cuda.get_device_name()); print(torch.cuda.is_available())"
```

## Run and reproduce

Run correctness checks first:

```bash
python tests/test_correctness.py
```

Then run the baseline benchmark and autotuning sweep:

```bash
python bench.py
python tune.py
python plot.py
```

For one shape:

```bash
python bench.py --single-shape 4096 4096
```

For profiler captures, with `nsys` and `ncu` available on `PATH`:

```bash
bash profile/run_profile.sh
```

## Benchmark methodology

`bench.py` uses Triton's benchmark helper after warmup and reports median
latency. Effective bandwidth counts one float32 read and one float32 write:

```text
effective GB/s = 2 * rows * columns * 4 bytes / elapsed time
```

This is a useful comparison metric, not a measurement of every physical byte
transferred by the hardware. Compare implementations on the same machine and
software stack, record the full environment, and rerun correctness tests after
any kernel or tuning change.

## Results status

Previously documented autotuning results were produced with configurations
whose `BLOCK_SIZE` could be smaller than `n_cols`. Those timings did not
represent a complete softmax for wide inputs and have been removed. Corrected
performance results should be published only after rerunning the revised
correctness and benchmark workflow on the documented GPU.

Nsight conclusions are also intentionally left unpublished until the metrics
template in `profile/nsight_notes.md` is populated with an actual capture.

## Limitations

- The current API accepts two-dimensional float32 CUDA tensors.
- Results are hardware-specific and are not expected to transfer unchanged.
- This is a focused kernel study, not a replacement for all production
  `torch.softmax` shapes, data types, dimensions, or backward passes.
- No performance number should be treated as current unless its raw CSV,
  environment, and passing correctness run are included.

## Attribution

The core kernel structure, occupancy calculation, and persistent-program
launcher are adapted from the
[official Triton fused-softmax tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html).
The repository's testing, benchmark orchestration, tuning experiments, plots,
and profiling workflow are project extensions around that educational
baseline.

Additional references:

- [Triton language documentation](https://triton-lang.org/main/index.html)
- [Nsight Compute documentation](https://docs.nvidia.com/nsight-compute/)
