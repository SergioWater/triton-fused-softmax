---
description: Run Nsight Systems + Nsight Compute on shape (4096, 4096)
---

Execute `bash profile/run_profile.sh`. When it completes:
1. Read `profile/reports/softmax_metrics.csv`
2. Update `profile/nsight_notes.md` with the new metrics table
3. Report duration, achieved occupancy, and memory throughput for both kernels
