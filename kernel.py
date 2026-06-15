"""
Triton Fused Softmax Kernel
===========================
Row-wise fused softmax implemented in Triton for NVIDIA (and AMD HIP) GPUs.

The fused kernel reads each row exactly once and writes it once, reducing
global memory traffic by ~4x compared to the naive PyTorch multi-pass
implementation (5MN+2M reads / 3MN+2M writes → MN reads / MN writes).

Exports
-------
softmax_kernel : triton.JITFunction
    The raw @triton.jit kernel (used directly or as a baseline for tuning).
softmax(x) : torch.Tensor -> torch.Tensor
    Launcher that selects BLOCK_SIZE, num_warps, num_stages from device
    properties and dispatches the persistent-program kernel.
naive_softmax(x) : torch.Tensor -> torch.Tensor
    Multi-pass PyTorch reference implementation for correctness / perf comparison.

Reference
---------
https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
"""

import torch
import triton
import triton.language as tl
from triton.runtime import driver

# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------

try:
    DEVICE = triton.runtime.driver.active.get_active_torch_device()
except AttributeError:
    cuda_index = torch.cuda.current_device() if torch.cuda.is_available() else 0
    DEVICE = torch.device("cuda", cuda_index)


# ---------------------------------------------------------------------------
# Backend helpers
# ---------------------------------------------------------------------------


def is_hip() -> bool:
    """Return True when running on an AMD HIP backend."""
    return triton.runtime.driver.active.get_current_target().backend == "hip"


def is_cdna() -> bool:
    """Return True when running on an AMD CDNA architecture (MI series)."""
    return is_hip() and triton.runtime.driver.active.get_current_target().arch in (
        "gfx940",
        "gfx941",
        "gfx942",
        "gfx90a",
        "gfx908",
    )


# ---------------------------------------------------------------------------
# Naive (multi-pass) reference implementation
# ---------------------------------------------------------------------------


def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    """Compute row-wise softmax of *x* using native PyTorch ops.

    Uses the max-subtraction trick for numerical stability.  This makes
    **5MN + 2M reads** and **3MN + 2M writes** to global memory, compared to
    the fused kernel's single read-write pass (MN + MN).

    Parameters
    ----------
    x:
        2-D float32 tensor of shape (M, N) on a CUDA device.

    Returns
    -------
    torch.Tensor
        Row-wise softmax of *x*, same shape and device.
    """
    # read  MN elements ; write M  elements
    x_max = x.max(dim=1)[0]
    # read MN + M elements ; write MN elements
    z = x - x_max[:, None]
    # read  MN elements ; write MN elements
    numerator = torch.exp(z)
    # read  MN elements ; write M  elements
    denominator = numerator.sum(dim=1)
    # read MN + M elements ; write MN elements
    ret = numerator / denominator[:, None]
    # total: read 5MN + 2M ; wrote 3MN + 2M
    return ret


# ---------------------------------------------------------------------------
# Fused Triton kernel
# ---------------------------------------------------------------------------


@triton.jit
def softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    num_stages: tl.constexpr,
):
    """Persistent row-wise softmax kernel.

    Each program handles one or more rows, iterating with a stride equal to
    the total number of programs (persistent kernel pattern).  BLOCK_SIZE must
    be the next power-of-two >= n_cols so the entire row fits in registers.

    Parameters (Triton ABI)
    -----------------------
    output_ptr / input_ptr : pointer to float32 tensors of shape (n_rows, n_cols).
    input_row_stride / output_row_stride : row strides (in elements).
    n_rows, n_cols : tensor dimensions.
    BLOCK_SIZE : compile-time constant – must be next_power_of_2(n_cols).
    num_stages : compile-time pipeline depth for software prefetching.
    """
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        # Pointer arithmetic to the start of this row
        row_start_ptr = input_ptr + row_idx * input_row_stride
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # Masked load; out-of-bounds lanes get -inf so they don't affect max/sum
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float("inf"))
        # Numerically stable softmax: subtract row max before exp
        row_minus_max = row - tl.max(row, axis=0)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        # Write result back to DRAM
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)


# ---------------------------------------------------------------------------
# Device properties (queried once at import time)
# ---------------------------------------------------------------------------

properties = driver.active.utils.get_device_properties(DEVICE.index)
NUM_SM = properties["multiprocessor_count"]
NUM_REGS = properties["max_num_regs"]
SIZE_SMEM = properties["max_shared_mem"]
WARP_SIZE = properties["warpSize"]
target = triton.runtime.driver.active.get_current_target()
kernels: dict = {}  # kernel cache (keyed by (BLOCK_SIZE, num_warps, num_stages))


# ---------------------------------------------------------------------------
# Softmax launcher
# ---------------------------------------------------------------------------


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Launch the fused Triton softmax kernel on a 2-D float32 tensor.

    Automatically selects BLOCK_SIZE, num_warps, and num_stages based on the
    column count and device capabilities. Uses the occupancy-based persistent
    kernel launch strategy described in the Triton softmax tutorial.

    Parameters
    ----------
    x:
        2-D float32 tensor of shape (M, N) residing on ``DEVICE``.

    Returns
    -------
    torch.Tensor
        Row-wise softmax of *x*, same shape, dtype, and device.
    """
    n_rows, n_cols = x.shape

    # BLOCK_SIZE must be next power-of-two >= n_cols so each row fits in SRAM
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    # Heuristic: use more warps for wider rows (more parallelism within a row)
    num_warps = min(max(BLOCK_SIZE // 32, 1), 8)

    # Software pipelining depth: larger SMEM enables deeper pipelines
    num_stages = 4 if SIZE_SMEM > 200_000 else 2

    # Allocate output buffer
    y = torch.empty_like(x)

    # Pre-compile (warmup) to read register and shared-memory usage
    kernel = softmax_kernel.warmup(
        y,
        x,
        x.stride(0),
        y.stride(0),
        n_rows,
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_stages=num_stages,
        num_warps=num_warps,
        grid=(1,),
    )
    kernel._init_handles()
    n_regs = kernel.n_regs
    size_smem = kernel.metadata.shared

    if is_hip():
        # On CDNA, accumulation VGPRs double the effective register pool
        NUM_GPRS = NUM_REGS * 2 if is_cdna() else NUM_REGS
        MAX_NUM_THREADS = properties["max_threads_per_sm"]
        max_num_waves = MAX_NUM_THREADS // WARP_SIZE
        occupancy = min(NUM_GPRS // WARP_SIZE // n_regs, max_num_waves) // num_warps
    else:
        occupancy = NUM_REGS // (n_regs * WARP_SIZE * num_warps)

    # Clamp by shared memory capacity
    occupancy = min(occupancy, SIZE_SMEM // size_smem)
    num_programs = min(NUM_SM * occupancy, n_rows)

    # Dispatch persistent kernel
    kernel[(num_programs, 1, 1)](y, x, x.stride(0), y.stride(0), n_rows, n_cols)
    return y


# ---------------------------------------------------------------------------
# Self-test (smoke test only – no benchmarking)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Device: {DEVICE}  |  SMs: {NUM_SM}  |  SMEM: {SIZE_SMEM // 1024} KB")
    torch.manual_seed(42)
    _x = torch.randn(256, 512, device=DEVICE)
    _y_triton = softmax(_x)
    _y_torch = torch.softmax(_x, dim=1)
    assert torch.allclose(_y_triton, _y_torch, atol=1e-5), "Smoke test FAILED"
    print("Smoke test PASSED (shape 256x512, atol=1e-5)")
