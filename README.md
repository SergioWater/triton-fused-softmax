# Triton Fused Softmax

GPU softmax benchmarking project built with Triton, PyTorch, and CUDA.

## What It Does

- Implements softmax as a custom Triton GPU kernel.
- Compares the kernel against PyTorch and a simple multi-step reference implementation.
- Tests multiple matrix sizes and kernel settings to measure where the custom version helps.
- Uses Nsight profiling tools to inspect GPU performance and memory behavior.
- Uses specialized Claude Code agents for benchmarking, profiling, and documentation, with their output reviewed before changes are accepted.

## Why It Matters

A basic softmax implementation can create several intermediate GPU memory reads and writes. This project combines those steps into one kernel so each row can be loaded, processed, and written back with less unnecessary memory traffic.

For the naive multi-step formulation used in this project, the fused approach reduces the expected intermediate memory traffic by about **4x**. That does not mean the kernel is 4x faster than PyTorch on every input; actual performance depends on matrix shape and GPU behavior.

## Measured Results

Benchmarks below were run on an NVIDIA RTX 3070 Ti. The custom Triton kernel is not faster on every shape, but it matches or beats PyTorch on several larger workloads.

| Shape | Triton | PyTorch | Relative to PyTorch |
| --- | ---: | ---: | ---: |
| 4096 x 2048 | 0.1299 ms | 0.1802 ms | 1.39x |
| 4096 x 4096 | 0.2540 ms | 0.2591 ms | 1.02x |
| 8192 x 4096 | 0.5048 ms | 0.5159 ms | 1.02x |
| 16384 x 4096 | 1.0096 ms | 1.2724 ms | 1.26x |

The repository also keeps the full benchmark workflow so results can be reproduced on other hardware.

## Tech

Python, Triton, PyTorch, CUDA, Nsight Compute, Claude Code

## Project Structure

```text
kernel.py                  Triton kernel and launcher
bench.py                   Benchmark runner
tune.py                    Kernel configuration testing
plot.py                    Benchmark charts
tests/                     Correctness checks
profile/                   GPU profiling workflow
.claude/                   Specialized AI-agent workflow
```

## Running Locally

```bash
conda activate triton_gpu
python tests/test_correctness.py
python bench.py
python tune.py
python plot.py
```

GPU profiling requires NVIDIA Nsight tools:

```bash
bash profile/run_profile.sh
```

## AI-Assisted Engineering Workflow

The project includes separate Claude Code agents for benchmark development, profiling, and documentation. Each agent has a limited responsibility and validation rules. Their work is reviewed before being accepted, so AI handles repetitive engineering tasks while the architecture, measurements, and final decisions remain human-controlled.

## References

- Triton fused softmax tutorial: https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
- Nsight Compute documentation: https://docs.nvidia.com/nsight-compute/
