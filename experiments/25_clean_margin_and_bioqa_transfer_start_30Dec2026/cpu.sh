#!/usr/bin/env bash
# Run one frozen stage using read-only archived inputs and a separate output directory.
set -euo pipefail
: "${ARCHIVE:?archive root}" "${DEST:?result root}"
cd "$(dirname "$0")/../.."
export HF_HOME="$ARCHIVE/hf_cache" HF_DATASETS_CACHE="$ARCHIVE/hf_cache/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$DEST/tmp"
mkdir -p "$TMPDIR"
py="$ARCHIVE/venv/bin/python"
p="$ARCHIVE/pool_1p5m"
case "$1" in
  pool)
    "$py" -u experiments/23*/prepare_qa_pool.py --broad-pool-dir "$ARCHIVE/qwen_pool" \
        --out-dir "$DEST/pool" --workers 16 ;;
  code)
    mkdir "$DEST/code"
    ln -s "$p"/train_{tokens,domain}.npy "$p/code_qa_scores.npz" "$DEST/code/"
    cp "$p"/code_qa_{dev,eval_target,eval_broad}.npz "$DEST/code/"
    "$py" -u experiments/21*/prepare_code_qa_split.py --pool-dir "$DEST/code" --workers 16 --reuse-frozen-code ;;
  audit)
    "$py" -u experiments/24*/run_part_a_c2_scaleup.py --audit-only --workers 24 \
        --exp21-pool-dir "$p" --exp21-legal-runs "$ARCHIVE/exp21_runs_legal_patent" \
        --exp21-legal-sherlock-runs "$ARCHIVE/sherlock_e21_npz/exp21_runs_legal_patent" \
        --exp21-pubmed-runs "$ARCHIVE/sherlock_e21_npz/exp21_runs_pubmed" \
        --exp22-pool-dir "$ARCHIVE/qwen_pool" --exp22-clean-runs "$ARCHIVE/exp22_runs_clean_paired" \
        --out "$DEST/audit.json" ;;
  *) exit 2 ;;
esac
