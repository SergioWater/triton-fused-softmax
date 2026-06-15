"""
tune.py – Autotuned Triton softmax kernel with @triton.autotune.

Searches over a grid of (BLOCK_SIZE, num_warps, num_stages) configurations,
compares the best-tuned variant against the baseline kernel from kernel.py,
and writes results/tuned_benchmark.csv.

Autotuning grid
---------------
BLOCK_SIZE in {1024, 2048, 4096}
num_warps  in {2, 4, 8}
num_stages in {1, 2, 3}
→ 27 configurations total, keyed on n_cols.

Usage
-----
    python tune.py

Output
------
    results/tuned_benchmark.csv  – per-shape tuning results and speedup vs baseline

Reference
---------
https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
"""

from __future__ import annotations

import csv
import os
from typing import List, Tuple

import torch
import triton
import triton.language as tl

from kernel import DEVICE, NUM_SM, NUM_REGS, SIZE_SMEM, WARP_SIZE, is_hip, is_cdna, softmax as baseline_softmax

# ---------------------------------------------------------------------------
# Autotune configuration grid
# ---------------------------------------------------------------------------

configs = [
    triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
    for bs in [1024, 2048, 4096]
    for w in [2, 4, 8]
    for s in [1, 2, 3]
]


@triton.autotune(configs=configs, key=["n_cols"])
@triton.jit
def softmax_kernel_tuned(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    num_stages: tl.constexpr,
):
    """Autotuned row-wise softmax kernel.

    Identical logic to the baseline ``softmax_kernel`` in kernel.py; the
    autotuner selects the best BLOCK_SIZE / num_warps / num_stages combination
    for each unique n_cols value.
    """
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        row_start_ptr = input_ptr + row_idx * input_row_stride
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float("inf"))
        row_minus_max = row - tl.max(row, axis=0)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)


# ---------------------------------------------------------------------------
# Tuned launcher (uses autotuned kernel with occupancy-based grid)
# ---------------------------------------------------------------------------


def softmax_tuned(x: torch.Tensor) -> torch.Tensor:
    """Launch the autotuned Triton softmax kernel on a 2-D float32 tensor.

    The autotuner handles BLOCK_SIZE, num_warps, and num_stages selection.
    The launch grid still uses the occupancy-based persistent-program count
    derived from NUM_SM.

    Parameters
    ----------
    x:
        2-D float32 tensor of shape (M, N) on ``DEVICE``.

    Returns
    -------
    torch.Tensor
        Row-wise softmax of *x*, same shape and device.
    """
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)

    # Use a conservative fixed grid; the autotuner will find the best config
    num_programs = min(NUM_SM * 4, n_rows)

    softmax_kernel_tuned[(num_programs, 1, 1)](
        y, x, x.stride(0), y.stride(0), n_rows, n_cols
    )
    return y


# ---------------------------------------------------------------------------
# Benchmark shapes
# ---------------------------------------------------------------------------

TUNE_SHAPES: List[Tuple[int, int]] = [
    (4096, 256),
    (4096, 512),
    (4096, 1024),
    (4096, 2048),
    (4096, 4096),
    (4096, 8192),
    (4096, 12288),
    (1024, 4096),
    (2048, 4096),
    (8192, 4096),
]

VRAM_LIMIT_BYTES = 8 * 1024**3


def _gbps(m: int, n: int, ms: float) -> float:
    """Effective bandwidth in GB/s (one read + one write of float32)."""
    return 2 * m * n * 4 / (ms * 1e6)


def _get_best_config(n_cols: int) -> dict:
    """Extract the best autotuned config for a given n_cols.

    Returns a dict with keys: best_block, best_warps, best_stages.
    Falls back to 'unknown' if the cache is not populated.
    """
    try:
        best = softmax_kernel_tuned.best_config
        return {
            "best_block": best.kwargs.get("BLOCK_SIZE", "?"),
            "best_warps": best.num_warps,
            "best_stages": best.num_stages,
        }
    except Exception:
        return {"best_block": "?", "best_warps": "?", "best_stages": "?"}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print(f"\nRunning autotuning benchmark on {DEVICE} ...")
    print(f"Grid: BLOCK_SIZE in {{1024,2048,4096}}, num_warps in {{2,4,8}}, num_stages in {{1,2,3}}")
    print(f"Total configs per shape: {len(configs)}\n")

    results = []

    for m, n in TUNE_SHAPES:
        est_bytes = m * n * 4 * 3
        if est_bytes > VRAM_LIMIT_BYTES:
            print(f"  [SKIP] {m}x{n} – estimated VRAM {est_bytes / 1024**3:.1f} GB > 8 GB limit")
            continue

        print(f"  Tuning {m:>6}x{n:<6} ...", end=" ", flush=True)
        try:
            x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)

            # Tuned kernel (autotuner runs on first call, then caches)
            torch.cuda.synchronize()
            tuned_q = triton.testing.do_bench(
                lambda: softmax_tuned(x),
                warmup=25,
                rep=100,
                quantiles=[0.5, 0.2, 0.8],
            )
            torch.cuda.synchronize()
            tuned_ms = tuned_q[0]

            # Baseline kernel
            torch.cuda.synchronize()
            base_q = triton.testing.do_bench(
                lambda: baseline_softmax(x),
                warmup=25,
                rep=100,
                quantiles=[0.5, 0.2, 0.8],
            )
            torch.cuda.synchronize()
            base_ms = base_q[0]

            cfg = _get_best_config(n)
            tuned_gbps = _gbps(m, n, tuned_ms)
            speedup = base_ms / tuned_ms

            row = {
                "rows": m,
                "cols": n,
                "best_block": cfg["best_block"],
                "best_warps": cfg["best_warps"],
                "best_stages": cfg["best_stages"],
                "triton_tuned_ms": round(tuned_ms, 4),
                "triton_tuned_gbps": round(tuned_gbps, 2),
                "speedup_vs_baseline": round(speedup, 3),
            }
            results.append(row)

            print(
                f"tuned={tuned_ms:.3f} ms ({tuned_gbps:.0f} GB/s) | "
                f"baseline={base_ms:.3f} ms | "
                f"speedup={speedup:.2f}x | "
                f"best_config=BLOCK_SIZE={cfg['best_block']},warps={cfg['best_warps']},stages={cfg['best_stages']}"
            )

        except torch.cuda.OutOfMemoryError:
            print(f"  [OOM] {m}x{n} – skipping")
            torch.cuda.empty_cache()

    # Write CSV
    if results:
        os.makedirs("results", exist_ok=True)
        csv_path = "results/tuned_benchmark.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"\nTuning results written to {csv_path}")

    # Print summary table
    print("\n" + "=" * 80)
    print(f"{'Shape':>12} | {'Tuned GB/s':>10} | {'Best Block':>10} | {'Warps':>5} | {'Stages':>6} | {'Speedup':>8}")
    print("-" * 80)
    for r in results:
        shape = f"{r['rows']}x{r['cols']}"
        print(
            f"{shape:>12} | {r['triton_tuned_gbps']:>10.1f} | "
            f"{str(r['best_block']):>10} | {str(r['best_warps']):>5} | "
            f"{str(r['best_stages']):>6} | {r['speedup_vs_baseline']:>7.2f}x"
        )
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
