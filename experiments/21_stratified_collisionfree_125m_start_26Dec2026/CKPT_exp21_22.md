# Checkpoint: Experiments 21 & 22 (`12-26-2026`)

## 1. Completed Stage A & Stage B Prep/Scoring Receipts (100% Done on Sherlock `/scratch`)

All data pools, decontaminations, and matched-granularity scores are **complete and frozen** on `/scratch/users/brando9/zipmix_icml2027/`:

- **Shared 1.5M-chunk GPT-2 pool** (`results/pool_manifest.json`): `1,500,000` unique 512-token chunks (`768.0M` distinct tokens, `150,000`/domain × 10 Pile domains, exact-hash + 13-gram decontaminated against both PubMed and Legal dev+eval sets) built in `3,818.5s` via direct HTTPS+zstd streaming (`57157680`).
- **Exp. 21 PubMed scores** (`results/pubmed_score_manifest.json`): `1,500,000` chunks scored with `chunk_gzip_max` (`729.26s` wall / `23,336.4` core-s on 32 cores), `chunk_tfidf_max` + `chunk_tfidf_centroid` (`114.36s` wall, **`204.1×` faster** in core-s), and collision-free `chunk_dsir` (`50,257` exact unigrams + `131,072` separate bigrams, `32.94s` wall, **`708.4×` faster**). Fixing DSIR's hash-collision bug raised `gzip_vs_dsir` Spearman to **`0.8726`**.
- **Exp. 21 Legal scores** (`results/legal_patent_score_manifest.json`): `1,500,000` chunks scored with `chunk_gzip_max` (`471.84s` wall / `15,098.8` core-s on 32 cores), `chunk_tfidf_max` + `chunk_tfidf_centroid` (`80.01s` wall, **`188.7×` faster**), and collision-free `chunk_dsir` (`26.82s` wall, **`563.0×` faster**).
- **Exp. 22 native Qwen2.5-0.5B pool & scores** (`../22_powered_cpt_positive_control_start_26Dec2026/results/qwen_pool_manifest.json`): `294,420` native Qwen2.5 512-token PubMed chunks (`152,144` Abstracts + `142,276` Central) + `198,721` broad chunks + native Qwen `chunk_tfidf_max` (`23.99s`), collision-free `chunk_dsir` (`6.08s`), and `chunk_gzip_max` (`5,043.6` core-s).

## 2. Live Cluster Saturation Blocker (`12-26-2026 19:22 CST`)

- **Sherlock `gpu`:** `zm-e21-pm` (**Job `57171554`**, 1 GPU, `--time=14:00:00`, resumable per arm, runs all 25 PubMed runs across seeds `210–214`) is cleanly queued (`PD (None)`). However, `brando9`'s Sherlock fairshare priority is `282,310` vs `1,250,000–1,400,000` at the top of the `gpu` queue (`0/44` user GPU jobs running after >2 hours), and `44/45` of the `QOSMaxSubmitJobPerUserLimit` is occupied by other projects.
- **Other reachable clusters (`nvidia-smi` checked `12-26-2026`):** `skampere1` (`8/8` A100-80GB at `98–100%`), `skampere2` (`8/8` H200-141GB allocated `86–123 GiB`), `mercury2` (`10/10` A4000-16GB at `79–100%`), `mercury1` (SSH connection closed).

## 3. Ready One-Line Launchers (Once a Sherlock Slot Clears)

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
