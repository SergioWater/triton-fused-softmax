#!/usr/bin/env bash
# =============================================================================
# profile/run_profile.sh
# =============================================================================
# Runs Nsight Systems (nsys) and Nsight Compute (ncu) profiling passes on the
# Triton fused softmax kernel at shape 4096x4096.
#
# Outputs land in profile/reports/:
#   softmax_nsys.nsys-rep          -- Nsight Systems timeline report
#   softmax_ncu.ncu-rep            -- Nsight Compute full kernel metrics
#   softmax_metrics.csv            -- Selected hardware counter CSV
#
# Prerequisites
# -------------
#   conda activate triton_gpu      (Python 3.12, torch>=2.11, triton>=3.6)
#   nsys and ncu must be on PATH   (typically /usr/local/cuda/bin or CUDA toolkit)
#
# Usage
# -----
#   cd /path/to/triton-fused-softmax
#   bash profile/run_profile.sh
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# 0. Environment
# ---------------------------------------------------------------------------

# Activate the triton_gpu conda environment if conda is available
if command -v conda &>/dev/null; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate triton_gpu
    echo "[profile] Activated conda env: triton_gpu"
else
    echo "[profile] WARNING: conda not found – assuming environment is already active."
fi

# Ensure we are in the repo root (script may be invoked from any directory)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "${SCRIPT_DIR}")"
cd "${REPO_ROOT}"
echo "[profile] Repo root: ${REPO_ROOT}"

# Create output directory
mkdir -p profile/reports

# ---------------------------------------------------------------------------
# 1. Nsight Systems – full timeline (CUDA + NVTX + OS runtime)
# ---------------------------------------------------------------------------
echo ""
echo "[profile] === Nsight Systems trace ==="
nsys profile \
    --trace=cuda,nvtx,osrt \
    --output=profile/reports/softmax_nsys \
    --force-overwrite=true \
    python bench.py --single-shape 4096 4096

echo "[profile] Nsight Systems report: profile/reports/softmax_nsys.nsys-rep"

# ---------------------------------------------------------------------------
# 2. Nsight Compute – full kernel metrics (roofline, memory, occupancy)
# ---------------------------------------------------------------------------
echo ""
echo "[profile] === Nsight Compute full metrics ==="
ncu \
    --set full \
    --target-processes all \
    --export profile/reports/softmax_ncu \
    --force-overwrite \
    python bench.py --single-shape 4096 4096

echo "[profile] Nsight Compute report: profile/reports/softmax_ncu.ncu-rep"

# ---------------------------------------------------------------------------
# 3. Nsight Compute – selected counter CSV for spreadsheet / nsight_notes.md
# ---------------------------------------------------------------------------
# Metrics collected:
#   sm__warps_active.avg.pct_of_peak_sustained_active  -- achieved occupancy
#   gpu__time_duration.sum                              -- kernel wall time
#   dram__bytes_read.sum.per_second                     -- DRAM read bandwidth
#   l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum      -- L1 global load sectors
#   smsp__warps_eligible.avg.per_cycle_active           -- IPC proxy (warp issue rate)
#   lts__t_sector_hit_rate.pct                          -- L2 hit rate
echo ""
echo "[profile] === Nsight Compute CSV metrics ==="
ncu \
    --csv \
    --metrics sm__warps_active.avg.pct_of_peak_sustained_active,\
gpu__time_duration.sum,\
dram__bytes_read.sum.per_second,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
smsp__warps_eligible.avg.per_cycle_active,\
lts__t_sector_hit_rate.pct \
    python bench.py --single-shape 4096 4096 \
    > profile/reports/softmax_metrics.csv

echo "[profile] CSV metrics: profile/reports/softmax_metrics.csv"

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
echo ""
echo "[profile] All profiling runs complete."
echo "  Open the .nsys-rep in Nsight Systems GUI for the timeline view."
echo "  Open the .ncu-rep  in Nsight Compute GUI for roofline and source view."
echo "  See profile/nsight_notes.md for a template to record observations."

chmod 755 "${BASH_SOURCE[0]}"
