# CKPT Exp11 (mirror of /workspace/zm-final-12-13-2026/CKPT.md)

- PREREG + code committed in 51447eb, before the data build and runs. prepare_retarget.py fixes (pickle module alias, float casts) committed with this checkpoint. The SNAP sha is 8042edf5....
- Data built on skampere1. pubmed_rescore_check max_abs_diff = 0 for both targets.
  - legal_patent: eval target 125, broad 505.
  - code_qa: target 127, broad 503.
- Launched 12-13-2026 6:55 PM PST on skampere1, workdir /lfs/skampere1/0/brando9/zip-mix-final-12-13-2026:
  - legal_patent shard0 on GPU 2, pid 1876782
  - legal_patent shard1 on GPU 2, pid 1876785
  - code_qa shard0 on GPU 3, pid 1876791
  - code_qa shard1 on GPU 3, pid 1876796
- Logs:
  - experiments/11_second_targets_replication_start_13Dec2026/logs/launch.log
  - experiments/11_second_targets_replication_start_13Dec2026/logs/train_<T>-shard<k>.log
- Runs: runs/<T>/shard<k>/<arm>_seed<s>/metrics.json, 54 per shard and 216 total.
- Expected finish: about 8:00 to 8:30 PM PST (about 1 min per run per shard).
- Pickup steps:
  1. Copy metrics/receipts (not .pt) into results/measured/<T>/shard{0,1}.
  2. Run python3 analyze.py.
  3. Run the independent recompute.
  4. Write results.md and update experiments/12 results.md.
  5. Mark the agent-sync claim DONE.

## 7:40 PM PST: DONE
- 216/216 complete; results ace50de; final conclusion 863c04c; agent-sync Exp11 DONE.
