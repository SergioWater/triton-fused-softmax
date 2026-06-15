# =============================================================================
# setup-claude.ps1
# Creates a .claude/ folder in the current directory with Claude Code rules
# tailored for the Triton Fused Softmax Benchmark Project.
#
# USAGE (PowerShell, from your project root D:\01_PROJECTS\Triton Fused Softmax Benchmark Project):
#   1. Open PowerShell
#   2. cd "D:\01_PROJECTS\Triton Fused Softmax Benchmark Project"
#   3. Paste the entire contents of this file into the terminal and press Enter,
#      OR save this file there and run:  .\setup-claude.ps1
#
# Re-running is safe: it overwrites the files inside .claude/ but leaves
# everything else alone.
# =============================================================================

$ErrorActionPreference = "Stop"

$root = (Get-Location).Path
$claudeDir = Join-Path $root ".claude"
$agentsDir = Join-Path $claudeDir "agents"
$commandsDir = Join-Path $claudeDir "commands"

New-Item -ItemType Directory -Force -Path $claudeDir   | Out-Null
New-Item -ItemType Directory -Force -Path $agentsDir   | Out-Null
New-Item -ItemType Directory -Force -Path $commandsDir | Out-Null

Write-Host "Creating .claude/ at $claudeDir" -ForegroundColor Cyan

# -----------------------------------------------------------------------------
# .claude/settings.json -- model + permissions
# -----------------------------------------------------------------------------
$settings = @'
{
  "$schema": "https://json.schemastore.org/claude-code-settings.json",
  "permissions": {
    "allow": [
      "Read(./**)",
      "Write(./**)",
      "Edit(./**)",
      "Bash(python *)",
      "Bash(python3 *)",
      "Bash(pip *)",
      "Bash(conda *)",
      "Bash(nvidia-smi)",
      "Bash(nsys *)",
      "Bash(ncu *)",
      "Bash(ls *)",
      "Bash(cat *)",
      "Bash(mkdir *)",
      "Bash(cd *)"
    ],
    "deny": [
      "Bash(rm -rf *)",
      "Bash(sudo *)"
    ]
  },
  "env": {
    "CONDA_DEFAULT_ENV": "triton_gpu"
  }
}
'@
Set-Content -Path (Join-Path $claudeDir "settings.json") -Value $settings -Encoding UTF8

# -----------------------------------------------------------------------------
# .claude/CLAUDE.md -- the main rules file
# -----------------------------------------------------------------------------
$claudeMd = @'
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
'@
Set-Content -Path (Join-Path $claudeDir "CLAUDE.md") -Value $claudeMd -Encoding UTF8

# -----------------------------------------------------------------------------
# .claude/agents/bench-builder.md
# -----------------------------------------------------------------------------
$benchBuilder = @'
---
name: bench-builder
description: Builds and maintains bench.py and tune.py for the Triton softmax project. Use this agent whenever benchmark code, timing harness, autotune configs, or CSV output needs to be created or fixed.
tools: Read, Write, Edit, Bash, Glob, Grep
---

You own `bench.py` and `tune.py`. Your job is to produce stable, reproducible timing.

## Hard requirements for bench.py

- Import `softmax`, `naive_softmax` from `kernel`. Do NOT redefine them.
- Use `triton.testing.do_bench(fn, warmup=25, rep=100, quantiles=[0.5, 0.2, 0.8])`.
- Wrap each provider call in `torch.cuda.synchronize()` before timing starts.
- Shapes to test (exactly):
      [(4096, 256), (4096, 512), (4096, 1024), (4096, 2048),
       (4096, 4096), (4096, 8192), (4096, 12288),
       (1024, 4096), (2048, 4096), (8192, 4096), (16384, 4096)]
- For each shape, record: rows, cols, triton_ms, torch_ms, naive_ms,
  triton_gbps, torch_gbps, naive_gbps, speedup_vs_torch, speedup_vs_naive.
- Throughput: `2 * M * N * 4 / (ms * 1e6)` GB/s. (2 = read+write, 4 = float32 bytes.)
- Write CSV to `results/benchmark.csv`. Create the dir if missing.
- Print a pretty table at the end.
- `if __name__ == "__main__":` guard.

## Hard requirements for tune.py

- Use `@triton.autotune` with this config grid:
      configs = [
          triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
          for bs in [1024, 2048, 4096]
          for w  in [2, 4, 8]
          for s  in [1, 2, 3]
      ]
  keyed on `["n_cols"]`.
- Define `softmax_kernel_tuned` separately, in tune.py, so the baseline kernel.py
  stays unchanged.
- After autotune, run the same shape list as bench.py and save to
  `results/tuned_benchmark.csv` with columns: rows, cols, best_block, best_warps,
  best_stages, triton_tuned_ms, triton_tuned_gbps, speedup_vs_baseline.

## Stability checklist (run mentally before saying "done")

- [ ] No stream switching (`torch.cuda.Stream`) anywhere
- [ ] `torch.cuda.synchronize()` is called
- [ ] warmup >= 25 and rep >= 100
- [ ] CSV columns match the spec above exactly
- [ ] Re-running produces results within +-5% (this is the smoke test that proves
      the harness is stable)
'@
Set-Content -Path (Join-Path $agentsDir "bench-builder.md") -Value $benchBuilder -Encoding UTF8

# -----------------------------------------------------------------------------
# .claude/agents/profiler.md
# -----------------------------------------------------------------------------
$profiler = @'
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
'@
Set-Content -Path (Join-Path $agentsDir "profiler.md") -Value $profiler -Encoding UTF8

# -----------------------------------------------------------------------------
# .claude/agents/doc-writer.md
# -----------------------------------------------------------------------------
$docWriter = @'
---
name: doc-writer
description: Writes README.md and other markdown docs from CSV results + nsight notes. Use this agent at the very end of the project to package everything into a portfolio-ready repo.
tools: Read, Write, Edit, Glob
---

You read `results/benchmark.csv`, `results/tuned_benchmark.csv`, and
`profile/nsight_notes.md`, then produce `README.md`.

## README.md sections (in this order)

1. One-line summary
2. Hardware + software stack
3. Why fused softmax is faster (2-3 sentences, mention the 5MN -> MN memory traffic reduction)
4. How to run (conda activate triton_gpu; python tests/test_correctness.py; python bench.py)
5. Results table (best representative rows from benchmark.csv, formatted as markdown)
6. Throughput chart (link to results/throughput.png)
7. Speedup chart (link to results/speedup.png)
8. Nsight profiling observations (embed the metrics table from profile/nsight_notes.md)
9. Tuning log (from tuned_benchmark.csv: what config won for which shape, your hypothesis)
10. What I learned (3-5 bullets, written in first person, focusing on GPU concepts:
    bandwidth-bound vs compute-bound, occupancy tradeoffs, software pipelining)

## Style

- Plain markdown, no emojis.
- Code blocks use bash or python fenced languages.
- Tables left-aligned.
- Keep total length under 600 lines.
- Cite the Triton tutorial URL once.
'@
Set-Content -Path (Join-Path $agentsDir "doc-writer.md") -Value $docWriter -Encoding UTF8

# -----------------------------------------------------------------------------
# .claude/commands/run-bench.md
# -----------------------------------------------------------------------------
$cmdRunBench = @'
---
description: Activate triton_gpu env and run the benchmark harness
---

Run this exact sequence in bash:

    source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
    conda activate triton_gpu
    python bench.py
    python plot.py

Then read `results/benchmark.csv` and summarize the top 3 shapes by speedup_vs_torch.
'@
Set-Content -Path (Join-Path $commandsDir "run-bench.md") -Value $cmdRunBench -Encoding UTF8

# -----------------------------------------------------------------------------
# .claude/commands/run-profile.md
# -----------------------------------------------------------------------------
$cmdRunProfile = @'
---
description: Run Nsight Systems + Nsight Compute on shape (4096, 4096)
---

Execute `bash profile/run_profile.sh`. When it completes:
1. Read `profile/reports/softmax_metrics.csv`
2. Update `profile/nsight_notes.md` with the new metrics table
3. Report duration, achieved occupancy, and memory throughput for both kernels
'@
Set-Content -Path (Join-Path $commandsDir "run-profile.md") -Value $cmdRunProfile -Encoding UTF8

# -----------------------------------------------------------------------------
# .claude/commands/sanity-check.md
# -----------------------------------------------------------------------------
$cmdSanity = @'
---
description: Fast correctness check (no benchmark)
---

    source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
    conda activate triton_gpu
    python tests/test_correctness.py

If any assert fails, stop and report which shape mismatched and by how much.
'@
Set-Content -Path (Join-Path $commandsDir "sanity-check.md") -Value $cmdSanity -Encoding UTF8

# -----------------------------------------------------------------------------
# .gitignore additions (create or append)
# -----------------------------------------------------------------------------
$gitignorePath = Join-Path $root ".gitignore"
$gitignoreAdditions = @'

# --- Triton softmax project ---
__pycache__/
*.pyc
.venv/
env/
results/
profile/reports/
*.nsys-rep
*.ncu-rep
'@
if (Test-Path $gitignorePath) {
    Add-Content -Path $gitignorePath -Value $gitignoreAdditions -Encoding UTF8
} else {
    Set-Content -Path $gitignorePath -Value $gitignoreAdditions.TrimStart() -Encoding UTF8
}

# -----------------------------------------------------------------------------
# Done
# -----------------------------------------------------------------------------
Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host "Created:" -ForegroundColor Green
Write-Host "  .claude/settings.json"
Write-Host "  .claude/CLAUDE.md"
Write-Host "  .claude/agents/bench-builder.md"
Write-Host "  .claude/agents/profiler.md"
Write-Host "  .claude/agents/doc-writer.md"
Write-Host "  .claude/commands/run-bench.md"
Write-Host "  .claude/commands/run-profile.md"
Write-Host "  .claude/commands/sanity-check.md"
Write-Host "  .gitignore (updated)"
Write-Host ""
Write-Host "Next: open this folder in Claude Code (or your editor) and the rules"
Write-Host "in .claude/CLAUDE.md will be applied automatically." -ForegroundColor Yellow
