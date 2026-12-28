# Checkpoint: Experiments 21 & 22 (`12-26-2026`)

## 1. Completed Stage A & Stage B Prep/Scoring Receipts (100% Done on Sherlock `/scratch`)

All data pools, decontaminations, and matched-granularity scores are **complete and frozen** on `/scratch/users/brando9/zipmix_icml2027/`:

- **Shared 1.5M-chunk GPT-2 pool** (`results/pool_manifest.json`): `1,500,000` unique 512-token chunks (`768.0M` distinct tokens, `150,000`/domain × 10 Pile domains, exact-hash + 13-gram decontaminated against both PubMed and Legal dev+eval sets) built in `3,818.5s` via direct HTTPS+zstd streaming (`57157680`).
- **Exp. 21 PubMed scores** (`results/pubmed_score_manifest.json`): `1,500,000` chunks scored with `chunk_gzip_max` (`729.26s` wall / `23,336.4` core-s on 32 cores), `chunk_tfidf_max` + `chunk_tfidf_centroid` (`114.36s` wall, **`204.1×` faster** in core-s), and collision-free `chunk_dsir` (`50,257` exact unigrams + `131,072` separate bigrams, `32.94s` wall, **`708.4×` faster**). Fixing DSIR's hash-collision bug raised `gzip_vs_dsir` Spearman to **`0.8726`**.
- **Exp. 21 Legal scores** (`results/legal_patent_score_manifest.json`): `1,500,000` chunks scored with `chunk_gzip_max` (`471.84s` wall / `15,098.8` core-s on 32 cores), `chunk_tfidf_max` + `chunk_tfidf_centroid` (`80.01s` wall, **`188.7×` faster**), and collision-free `chunk_dsir` (`26.82s` wall, **`563.0×` faster**).
- **Exp. 22 native Qwen2.5-0.5B pool & scores** (`../22_powered_cpt_positive_control_start_26Dec2026/results/qwen_pool_manifest.json`): `294,420` native Qwen2.5 512-token PubMed chunks (`152,144` Abstracts + `142,276` Central) + `198,721` broad chunks + native Qwen `chunk_tfidf_max` (`23.99s`), collision-free `chunk_dsir` (`6.08s`), and `chunk_gzip_max` (`5,043.6` core-s).

## 2. Live Failover Execution on `mercury2` (`12-27-2026 10:22 PST`)

- **Exp. 21 PubMed (`25/25` runs):** **COMPLETE** on Sherlock (`57181755`, 48/80 GB GPU) and merged to `origin/main` (`913f8e0`, `87d3c55`).
- **Sherlock SSH ControlMaster expiry:** `57224967` (`zm-e21-lg`) and `57224970` (`zm-e22-cpt`) remain queued on Sherlock, but the 12h ControlMaster socket expired (`Permission denied`); per `compute-launch` rules (never trigger Duo), we failed over to free empty RTX A4000 (16 GB) GPUs on `mercury2` (SNAP) using `/dfs/scratch0/brando9/zipmix_icml2027/` (zero writes to `/lfs/mercury2/0`).
- **Hardware / serving deviation (Rule 75):** Mathematically identical effective batch sizes via gradient accumulation on 16 GB RTX A4000s (`torch 2.6.0+cu124`, `transformers 5.27.1`, `datasets 3.6.0`):
  - **Exp. 22 (`tmux zipmix_m2_e22`, 15 runs + `base_unmodified`):** `--micro-batch 4 --grad-accum 8` (`eff_batch=32`, identical to Sherlock) on **GPUs `5, 6, 7`** (GPU 5: `--eval-base` + `seed 310`; GPU 6: `seed 311`; GPU 7: `seed 312`). Verified via `nvidia-smi`: `6,183–10,745 MiB / 16,376 MiB`, `99–100%` util during training.
  - **Exp. 21 Legal (`tmux zipmix_m2_e21lg`, 25 runs, seeds `210–214`):** `--batch-size 64 --grad-accum 4` (`micro_batch=16`, `eff_batch=64`, identical to Sherlock) on **GPUs `0, 1, 4, 9`** (GPU 0: `210, 214`; GPU 1: `211`; GPU 4: `212`; GPU 9: `213`). Verified via `nvidia-smi`: `7,263 MiB / 16,376 MiB`, `84–97%` util during 44.9M DoGE proxy fit.
  - Occupied GPUs on `mercury2` (e.g., GPU 8) were left completely untouched.

## 2b. Wave-2 Derisking Execution (`12-28-2026 14:14 CST`)

- **Exp. 21 Legal Sherlock `57224967` (`zm-e21-lg`):** Completed `25/25` (`COMPLETED 0:0`, `11:01:33` on 48 GB L40S `sh04-07n11`, native `batch_size=64`). Cross-hardware replication receipt committed at [`results/legal_patent_analysis_sherlock.json`](results/legal_patent_analysis_sherlock.json) (`U3 = -0.00333`, `t_4 [-0.0080, +0.0013]`, `4/1` seeds, matching `mercury2` `-0.00335` to `0.00002` nats/token).
- **Exp. 22 Seed 311 Clean Single-Environment Rerun (`mercury2` GPU `4`, `tmux zipmix_m2_e22_s311`):** Running all 5 arms (`token_proportional`, `target_only_flat`, `target_only_gzip_max_tilt4x`, `target_only_tfidf_max_tilt4x`, `target_only_dsir_tilt4x`) + `base_unmodified` inside ONE pinned offline environment (`torch 2.6.0+cu124`, `transformers 4.51.3`, `datasets 3.6.0`, `--micro-batch 4 --grad-accum 8`, output `/dfs/scratch0/brando9/zipmix_icml2027/exp22_runs_seed311_4513/`, log `/dfs/scratch0/brando9/zipmix_icml2027/logs/e22_s311_clean.log`, est. `~10.5`h total for all 5 arms; first 2 arms `token_proportional` + `target_only_flat` complete in `~4.2`h).
- **Exp. 21 `code_qa` 3rd Target Prep + 512-tok OS CPU Microbenchmark (Sherlock `normal` `57329336`, `zm-e21-code-prep`):** Running on `sh03-01n52` (32 CPUs, 64G); already passed exhaustive 13-gram decontamination against all `1.5M` train chunks (`0` exact hits, `843/3,200` 13-gram hits dropped, `0` retained overlaps) and scoring all `1.5M` chunks for `code_qa` + running `run_timing_microbench.py` (512-tok).
- **Exp. 23 Powered Bio-QA CPT Prep (Sherlock `normal` `57329530`, `zm-e23-prep`):** Queued on Sherlock `normal` with `PYTHONPATH=/scratch/users/brando9/zipmix_icml2027/pylib_ds4` (`datasets==4.0.0`).
- **Sherlock `gpu` QOS:** At `100/100` (sibling projects); once slots drop `< 100`, submit `run_e21_code_s{210..214}.sh` (25 runs) and `run_e23_s{320..322}.sh` (15 runs + base) on `--constraint="GPU_GEN:HPR|GPU_GEN:LOV"`.

## 3. Superseded Sherlock Launchers (Historical Reference)

`57171554` (`zm-e21-pm`) is already queued and will run automatically. Once 1 Slurm slot frees up (or `57171554` completes), launch Legal (25 runs) and Exp. 22 CPT (15 runs + base) with:

```bash
# Exp 21 Legal (25 runs, 1 GPU, resumable):
sherlockctl exec 'sbatch --job-name=zm-e21-lg --partition=gpu --gres=gpu:1 --constraint="GPU_GEN:HPR|GPU_GEN:LOV|GPU_GEN:AMP" --cpus-per-task=8 --mem=48G --time=14:00:00 --output=/scratch/users/brando9/zipmix_icml2027/logs/e21_lg_1gpu_%j.out --wrap="export HF_HOME=/scratch/users/brando9/zipmix_icml2027/hf_cache TOKENIZERS_PARALLELISM=false; for S in 210 211 212 213 214; do /home/users/brando9/venvs/main/bin/python3 /scratch/users/brando9/zipmix_icml2027/repo/experiments/21_stratified_collisionfree_125m_start_26Dec2026/train_exp21.py --pool-dir /scratch/users/brando9/zipmix_icml2027/exp21_pool --target legal_patent --out-dir /scratch/users/brando9/zipmix_icml2027/exp21_runs_legal_patent --seed \$S; done"'

# Exp 22 Qwen2.5-0.5B CPT (15 runs + base, 1 GPU, resumable):
sherlockctl exec 'sbatch --job-name=zm-e22-cpt --partition=gpu --gres=gpu:1 --constraint="GPU_GEN:HPR|GPU_GEN:LOV|GPU_GEN:AMP" --cpus-per-task=8 --mem=48G --time=14:00:00 --output=/scratch/users/brando9/zipmix_icml2027/logs/e22_cpt_1gpu_%j.out --wrap="export HF_HOME=/scratch/users/brando9/zipmix_icml2027/hf_cache TOKENIZERS_PARALLELISM=false; ARMS=(token_proportional target_only_flat target_only_gzip_max_tilt4x target_only_tfidf_max_tilt4x target_only_dsir_tilt4x); for S in 310 311 312; do for i in \${!ARMS[@]}; do EXTRA=\"\"; [ \$S -eq 310 ] && [ \$i -eq 0 ] && EXTRA=\"--eval-base\"; /home/users/brando9/venvs/main/bin/python3 /scratch/users/brando9/zipmix_icml2027/repo/experiments/22_powered_cpt_positive_control_start_26Dec2026/train_exp22.py --qwen-pool-dir /scratch/users/brando9/zipmix_icml2027/exp22_qwen_pool --out-dir /scratch/users/brando9/zipmix_icml2027/exp22_runs --arm \${ARMS[\$i]} --seed \$S --tokens 60000000 \$EXTRA; done; done"'
```

Post-completion analysis commands:
```bash
sherlockctl exec '/home/users/brando9/venvs/main/bin/python3 /scratch/users/brando9/zipmix_icml2027/repo/experiments/21_stratified_collisionfree_125m_start_26Dec2026/analyze.py --run-dir /scratch/users/brando9/zipmix_icml2027/exp21_runs_pubmed --target pubmed --out /scratch/users/brando9/zipmix_icml2027/exp21_runs_pubmed/pubmed_analysis.json && /home/users/brando9/venvs/main/bin/python3 /scratch/users/brando9/zipmix_icml2027/repo/experiments/21_stratified_collisionfree_125m_start_26Dec2026/analyze.py --run-dir /scratch/users/brando9/zipmix_icml2027/exp21_runs_legal_patent --target legal_patent --out /scratch/users/brando9/zipmix_icml2027/exp21_runs_legal_patent/legal_patent_analysis.json && /home/users/brando9/venvs/main/bin/python3 /scratch/users/brando9/zipmix_icml2027/repo/experiments/22_powered_cpt_positive_control_start_26Dec2026/analyze.py --run-dir /scratch/users/brando9/zipmix_icml2027/exp22_runs --out /scratch/users/brando9/zipmix_icml2027/exp22_runs/analysis.json'
```
