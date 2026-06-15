# Triton Fused Softmax Benchmark Project -- Claude Rules

## Environment

- OS: WSL2 Ubuntu on Windows 11
- GPU: NVIDIA RTX 3070 Ti (48 SMs, 8 GB VRAM, 608 GB/s peak bandwidth, CC 8.6, Ampere GA104)
- Python env: conda env named `triton_gpu`. ALWAYS activate it before running any Python:
      conda activate triton_gpu
- Key libs: torch >= 2.11, triton >= 3.6, matplotlib, pandas, numpy
- Profilers: Nsight Systems (`nsys`) + Nsight Compute (`ncu`) -- installed on Windows host,
  also available in WSL via `sudo apt install nsight-systems nsight-compute` if needed.

## Project goal

Custom Triton fused softmax kernel, benchmarked against PyTorch + naive softmax, profiled
with Nsight, packaged as a portfolio repo.

## Repo layout (target)

    triton-fused-softmax/
    |-- README.md
    |-- requirements.txt
    |-- kernel.py             # Triton softmax kernel + launcher only
    |-- bench.py              # Benchmark harness (warmup, sync, median, CSV out)
    |-- tune.py               # @triton.autotune experiments
    |-- plot.py               # Charts from results/benchmark.csv
    |-- results/
    |   |-- benchmark.csv
    |   |-- throughput.png
    |   |-- speedup.png
    |-- profile/
    |   |-- nsight_notes.md
    |   |-- screenshots/
    |-- tests/
    |   |-- test_correctness.py

## Coding rules (do not violate)

1. **No duplication.** `kernel.py` is the single source of truth for `softmax_kernel`,
   `softmax()`, and `naive_softmax()`. `bench.py`, `tune.py`, `tests/` MUST import from it.
   Never re-paste the kernel into another file.
2. **No side effects on import.** `kernel.py` must not run benchmarks, plots, or asserts
   at module load. Anything executable goes behind `if __name__ == "__main__":`.
3. **One concern per file.** kernel = kernel. bench = timing. tune = autotune. plot = plotting.
4. **GPU timing must include:** >= 25 warmup iters, `torch.cuda.synchronize()` before and
   after, 100+ measured iters, report the median (not mean). Use `triton.testing.do_bench`
   only with `quantiles=[0.5, 0.2, 0.8]` and explicit warmup/rep args.
5. **No hidden state.** No `getattr(torch, DEVICE.type).Stream()` magic in bench code --
   stick to default stream + explicit sync. The original benchmark CSV showed catastrophic
   instability (0.005 GB/s readings) precisely because of stream switching without sync.
6. **Type hints + docstrings** on every public function. Keep them short.
7. **No copy-paste from the tutorial without understanding.** If a line is not obvious,
   add a one-line comment explaining what it does.
8. **Matplotlib backend:** always `matplotlib.use("Agg")` BEFORE `import matplotlib.pyplot`.
   WSL has no display.
9. **Output paths are relative** to the project root, never absolute Windows paths.
10. **CUDA visibility:** assume exactly one GPU. Use `torch.device("cuda", 0)`.

## Performance rules

- Target: Triton kernel within 20% of `torch.softmax` for n_cols <= 4096, and matching
  or beating naive softmax everywhere.
- 3070 Ti peak bandwidth = 608 GB/s. Anything reporting > 700 GB/s is a measurement bug.
- If a benchmark row drops below 50 GB/s for the Triton or torch column on shapes where
  the kernel previously hit 200+ GB/s, that is a measurement bug, not a real result.
  Re-run with longer warmup before reporting.

## Subagent usage

This project has three specialized subagents (in `.claude/agents/`):
- `bench-builder` -- writes/maintains bench.py and tune.py
- `profiler` -- writes the Nsight workflow and parses `ncu --csv` output
- `doc-writer` -- writes README.md and profile/nsight_notes.md from CSV results

Invoke them with the `/agents` command in Claude Code, or via subagent delegation.

## Commands available

- `/run-bench` -- activate env, run bench.py, dump CSV + plot
- `/run-profile` -- run nsys + ncu on bench.py with a single shape
- `/sanity-check` -- run tests/test_correctness.py only (fast, no benchmark)

## Things NOT to do

- Do not edit `kernel.py` to add benchmark code back into it.
- Do not commit `.nsys-rep` or `.ncu-rep` files -- they are huge. Commit screenshots
  and the parsed CSV instead.
- Do not change `num_warps` / `num_stages` defaults in `kernel.py`. Tuning happens
  in `tune.py` via autotune, so the baseline kernel stays comparable across runs.
- Do not use `pip install` outside the `triton_gpu` conda env.
