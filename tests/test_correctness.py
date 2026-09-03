"""
tests/test_correctness.py – Correctness tests for the Triton fused softmax.

Compares both the baseline and autotuned Triton kernels against
``torch.softmax`` on a set of shapes chosen to exercise:
  - Non-power-of-two column counts (masking path)
  - Very small and very large shapes
  - Square shapes
  - Shapes wider than a single BLOCK_SIZE (12800, 12288)

Usage
-----
    python tests/test_correctness.py

All tests use ``torch.allclose`` with atol=1e-5 (rtol=0).  float32 arithmetic
in Triton uses fast approximate intrinsics (``__expf``), so exact bit-equality
is not expected, but differences of order 1e-6 are typical.

Reference
---------
https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
"""

from __future__ import annotations

import sys
import os

# Allow running from repo root without installing as a package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from kernel import DEVICE, softmax
from tune import softmax_tuned

# ---------------------------------------------------------------------------
# Test shapes
# ---------------------------------------------------------------------------

TEST_SHAPES = [
    (1823, 781),    # non-power-of-two rows and cols
    (1, 128),       # single-row edge case
    (512, 512),     # square, moderate size
    (4096, 256),    # wide M, narrow N
    (4096, 4096),   # large square
    (128, 12800),   # N > 8192, exercises large BLOCK_SIZE path
    (512, 12288),   # N == 12288 (a common transformer head dimension)
]

ATOL = 1e-5


def test_shape(shape: tuple[int, int], atol: float = ATOL) -> None:
    """Assert that Triton softmax matches torch.softmax on *shape*.

    Parameters
    ----------
    shape : (M, N) tensor dimensions
    atol  : absolute tolerance for torch.allclose

    Raises
    ------
    AssertionError if outputs differ by more than *atol*.
    """
    m, n = shape
    torch.manual_seed(0)
    x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)

    y_torch = torch.softmax(x, dim=1)

    for name, implementation in (
        ("baseline", softmax),
        ("autotuned", softmax_tuned),
    ):
        y_triton = implementation(x)
        max_diff = (y_triton - y_torch).abs().max().item()

        assert torch.allclose(y_triton, y_torch, atol=atol, rtol=0), (
            f"FAIL {name} shape={shape}: max |triton - torch| = "
            f"{max_diff:.2e} (atol={atol})"
        )
        print(
            f"PASS  {name:<9} shape={shape[0]:>6}x{shape[1]:<6}  "
            f"max_diff={max_diff:.2e}"
        )


def main() -> None:
    print(f"Device: {DEVICE}")
    print(f"Testing {len(TEST_SHAPES)} shapes with atol={ATOL}\n")
    failures = 0
    for shape in TEST_SHAPES:
        try:
            test_shape(shape)
        except AssertionError as exc:
            print(exc)
            failures += 1

    print()
    if failures == 0:
        print(f"All {len(TEST_SHAPES)} correctness tests PASSED.")
    else:
        print(f"{failures}/{len(TEST_SHAPES)} tests FAILED.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
