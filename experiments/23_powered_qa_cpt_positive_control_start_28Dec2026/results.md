# Experiment 23 Results: Powered Biomedical-QA Continual Pretraining Positive Control (`12-29-2026`)

**Status:** RUNNING / STAGE 1 COMPLETE (`Stage 1` globally decontaminated pool prep & all 4 scorers completed on `mercury2` CPU -> shared DFS `/dfs/scratch0/brando9/zipmix_icml2027/exp23_qa_pool/`; `Stage 2` GPU training staged pending GPU slot)
**Last updated:** `12-29-2026 15:25 CST`

## Phase Table

| Phase | Target / Scope | Status | Notes |
|---|---|---|---|
| Stage 0 | Pre-registration (`PREREG.md`) & unit tests (`test_exp23.py`, 3/3 passing) | DONE | Frozen pre-GPU with global template-invariant 8/13-gram decontam, `--broad-pool-dir` audit, & 5 seeds (`320–324`, $t_4$) |
| Stage 1 | Native Qwen2.5 Bio-QA pool prep, global decontam vs 5,261 MCQ items + broad pool, and 4-scorer pass (`prepare_qa_pool.py`) | DONE | Completed in `538.0s` (`results/qa_pool_manifest.json`); `110,210` Bio-QA chunks + `198,720/198,721` clean broad chunks (`verified_global_decontam = true`) |
| Stage 2 | `Qwen/Qwen2.5-0.5B` CPT (`30.0M` exact native Qwen tokens, 25 runs + base, 5 seeds `320–324`) | PENDING (GPU-GATED) | `0/20` `mercury*` GPUs idle (`0/44` SNAP total) & Sherlock `gpu` QOS at `100/100`; ready 1-command launcher staged below |
| Stage 3 | Two-way + paired-$t_4$ analysis (`analyze.py`) | PENDING | Pending Stage 2 |

## Stage 1 Verified Decontamination & Scoring Receipt ([`results/qa_pool_manifest.json`](results/qa_pool_manifest.json))

- **Strict global decontamination (`5,261` held-out MCQ items indexed: `9,354` normalized question/prompt keys + `507,394` 13-grams):**
  - `medmcqa_train`: `148,777` clean standalone QA docs (`3,709` benchmark-overlap dropped, `30,326` duplicate questions dropped, `3,216` cross-holdout 13-gram overlaps dropped) $\to$ **`45,210`** standalone 512-token native Qwen2.5 training chunks.
  - `pubmedqa_artificial`: `211,040` clean standalone QA docs (`82` benchmark-overlap dropped, `147` duplicate questions dropped, `90` cross-holdout 13-gram overlaps dropped) $\to$ **`65,000`** standalone 512-token native Qwen2.5 training chunks.
  - **Combined Bio-QA pool:** **`110,210`** native Qwen2.5 (`vocab_size = 151,665`, `seq_len = 512`) training chunks, **`64`** dev blocks, **`1,024`** eval target blocks (`verified_global_decontam = true`).
  - **Broad-pool audit (`198,721` native Qwen broad Pile chunks):** **`198,720 / 198,721`** clean chunks retained (`1` benchmark-overlapping chunk dropped via `clean_broad_indices.npy`).
- **Scoring runtime (`110,210` chunks vs `64` dev blocks, `16` CPU workers):**
  - Collision-free DSIR (`151,665` exact unigrams + `262,144` separate bigrams, $\alpha = 0.01$): **`1.71 s`** wall (`1.0×`).
  - Sparse TF-IDF (`chunk_tfidf_max` + `chunk_tfidf_centroid`): **`7.65 s`** wall (`4.5×` DSIR wall).
  - `chunk_gzip_max`: **`83.86 s`** wall (**`49.0×`** DSIR wall, **`11.0×`** TF-IDF wall; **`1,341.7`** nominal core-s = **`784.9×`** DSIR, **`175.4×`** TF-IDF).
- **Rank correlations across `110,210` Bio-QA chunks:** `dsir_vs_tfidf_cent = 0.6074`, `gzip_vs_tfidf_max = 0.2396`, `gzip_vs_dsir = 0.1633`, `gzip_vs_tfidf_cent = 0.0972` (low gzip–lexical rank overlap on QA-formatted chunks ensures high discriminatory leverage once Stage 2 GPU runs execute).

### Ready-to-Run Stage 2 GPU Launcher (`mercury2` 16 GB A4000 `--micro-batch 4 --grad-accum 8`, Resumable)

```bash
export WORK=/dfs/scratch0/brando9/zipmix_icml2027 HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
ARMS=(broad_dominant_5pct bioqa_50pct_flat bioqa_50pct_gzip_max_tilt4x bioqa_50pct_tfidf_cent_tilt4x bioqa_50pct_dsir_tilt4x)
for S in 320 321 322 323 324; do
  for i in "${!ARMS[@]}"; do
    EXTRA=""; [ "$S" -eq 320 ] && [ "$i" -eq 0 ] && EXTRA="--eval-base"
    CUDA_VISIBLE_DEVICES=0 $WORK/venv/bin/python $WORK/zip-mix/experiments/23_powered_qa_cpt_positive_control_start_28Dec2026/train_exp23.py \
      --qa-pool-dir $WORK/exp23_qa_pool --broad-pool-dir $WORK/qwen_pool --out-dir $WORK/exp23_runs \
      --arm "${ARMS[$i]}" --seed "$S" --tokens 30000000 --micro-batch 4 --grad-accum 8 $EXTRA
  done
done
```

**TLDR-end:** [zip-mix: Exp 23 powered Bio-QA CPT positive control] Completed globally decontaminated Stage 1 Bio-QA pool preparation and 4-method scoring (`110,210` Bio-QA chunks + `198,720/198,721` clean broad chunks, `0` retained benchmark overlaps, `gzip` `49.0×` wall / `784.9×` core-s costlier than DSIR); Stage 2 25-run `Qwen2.5-0.5B` CPT is staged on `/dfs/scratch0/brando9/zipmix_icml2027/exp23_qa_pool/` awaiting a free GPU.
