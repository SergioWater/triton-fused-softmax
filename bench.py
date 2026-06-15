"""
bench.py – Benchmark Triton fused softmax vs torch.softmax vs naive_softmax.

Measures latency and effective memory bandwidth (GB/s) for a fixed set of
(rows, cols) shapes.  Results are written to results/benchmark.csv and a
formatted table is printed to stdout.

Usage
-----
    python bench.py                          # run all shapes
    python bench.py --single-shape 4096 4096 # run one shape (used by profiling scripts)

Timing methodology
------------------
* triton.testing.do_bench(fn, warmup=25, rep=100, quantiles=[0.5, 0.2, 0.8])
* torch.cuda.synchronize() before and after each timed section.
* No CUDA stream switching (avoids the instability seen in the original benchmark).
* GB/s computed as: 2 * M * N * sizeof(float32) / (median_ms * 1e6)
  (one read pass + one write pass, 4 bytes per element).
* Bandwidth ceiling for RTX 3070 Ti is 608 GB/s; values above 700 indicate a
  measurement artefact.

Reference
---------
https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import List, Tuple

import torch
import triton

from kernel import DEVICE, naive_softmax, softmax

# ---------------------------------------------------------------------------
# Shape list
# ---------------------------------------------------------------------------

DEFAULT_SHAPES: List[Tuple[int, int]] = [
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
    (16384, 4096),
]

# Approximate VRAM requirement (bytes) per shape at float32
_BYTES_PER_SHAPE = lambda m, n: m * n * 4 * 3  # input + output + torch ref
VRAM_LIMIT_BYTES = 8 * 1024**3  # 8 GB


def _gbps(m: int, n: int, ms: float) -> float:
    """Effective memory bandwidth in GB/s.

    Accounts for one read and one write of the MxN float32 tensor.

    Parameters
    ----------
    m, n : tensor dimensions
    ms   : median latency in milliseconds
    """
    return 2 * m * n * 4 / (ms * 1e6)


def _bench_shape(
    m: int,
    n: int,
    warmup: int = 25,
    rep: int = 100,
) -> dict:
    """Benchmark all three providers on a single (m, n) shape.

    Returns a dict with keys matching the CSV column headers.
    """
    x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)

    # --- Triton ---
    torch.cuda.synchronize()
    t_q = triton.testing.do_bench(
        lambda: softmax(x),
        warmup=warmup,
        rep=rep,
        quantiles=[0.5, 0.2, 0.8],
    )
    torch.cuda.synchronize()
    triton_ms = t_q[0]

    # --- Torch ---
    torch.cuda.synchronize()
    to_q = triton.testing.do_bench(
        lambda: torch.softmax(x, dim=-1),
        warmup=warmup,
        rep=rep,
        quantiles=[0.5, 0.2, 0.8],
    )
    torch.cuda.synchronize()
    torch_ms = to_q[0]

    # --- Naive ---
    torch.cuda.synchronize()
    n_q = triton.testing.do_bench(
        lambda: naive_softmax(x),
        warmup=warmup,
        rep=rep,
        quantiles=[0.5, 0.2, 0.8],
    )
    torch.cuda.synchronize()
    naive_ms = n_q[0]

    triton_gbps = _gbps(m, n, triton_ms)
    torch_gbps = _gbps(m, n, torch_ms)
    naive_gbps = _gbps(m, n, naive_ms)

    return {
        "rows": m,
        "cols": n,
        "triton_ms": round(triton_ms, 4),
        "torch_ms": round(torch_ms, 4),
        "naive_ms": round(naive_ms, 4),
        "triton_gbps": round(triton_gbps, 2),
        "torch_gbps": round(torch_gbps, 2),
        "naive_gbps": round(naive_gbps, 2),
        "speedup_vs_torch": round(torch_ms / triton_ms, 3),
        "speedup_vs_naive": round(naive_ms / triton_ms, 3),
    }


def run_benchmark(shapes: List[Tuple[int, int]]) -> List[dict]:
    """Run benchmark over *shapes*, skipping any that would exceed VRAM limit.

    Returns a list of result dicts (one per shape).
    """
    results = []
    for m, n in shapes:
        if _BYTES_PER_SHAPE(m, n) > VRAM_LIMIT_BYTES:
            print(f"  [SKIP] {m}x{n} – estimated VRAM {_BYTES_PER_SHAPE(m, n) / 1024**3:.1f} GB > 8 GB limit")
            continue
        print(f"  Benchmarking {m:>6}x{n:<6} ...", end=" ", flush=True)
        try:
            row = _bench_shape(m, n)
            results.append(row)
            print(
                f"triton={row['triton_ms']:.3f} ms ({row['triton_gbps']:.0f} GB/s) | "
                f"torch={row['torch_ms']:.3f} ms ({row['torch_gbps']:.0f} GB/s) | "
                f"naive={row['naive_ms']:.3f} ms ({row['naive_gbps']:.0f} GB/s) | "
                f"speedup_vs_torch={row['speedup_vs_torch']:.2f}x"
            )
        except torch.cuda.OutOfMemoryError:
            print(f"  [OOM] {m}x{n} – skipping")
            torch.cuda.empty_cache()
    return results


def write_csv(results: List[dict], path: str) -> None:
    """Write benchmark results to *path* as CSV."""
    if not results:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults written to {path}")


def print_table(results: List[dict]) -> None:
    """Print a human-readable summary table to stdout."""
    if not results:
        print("No results to display.")
        return

    header = (
        f"{'Shape':>12} | {'Triton ms':>10} | {'Torch ms':>9} | {'Naive ms':>9} | "
        f"{'Triton GB/s':>11} | {'Torch GB/s':>10} | {'Naive GB/s':>10} | "
        f"{'vs Torch':>9} | {'vs Naive':>9}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for r in results:
        shape = f"{r['rows']}x{r['cols']}"
        print(
            f"{shape:>12} | {r['triton_ms']:>10.4f} | {r['torch_ms']:>9.4f} | {r['naive_ms']:>9.4f} | "
            f"{r['triton_gbps']:>11.1f} | {r['torch_gbps']:>10.1f} | {r['naive_gbps']:>10.1f} | "
            f"{r['speedup_vs_torch']:>8.2f}x | {r['speedup_vs_naive']:>8.2f}x"
        )
    print(sep + "\n")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Triton fused softmax vs torch and naive implementations."
    )
    parser.add_argument(
        "--single-shape",
        nargs=2,
        type=int,
        metavar=("M", "N"),
        help="Benchmark a single shape M N (used by profiling scripts).",
    )
    args = parser.parse_args()

    if args.single_shape:
        shapes = [tuple(args.single_shape)]
    else:
        shapes = DEFAULT_SHAPES

    print(f"\nRunning softmax benchmark on {DEVICE} ...")
    results = run_benchmark(shapes)

    print_table(results)
    write_csv(results, "results/benchmark.csv")


if __name__ == "__main__":
    main()
