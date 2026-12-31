#!/usr/bin/env bash
# One finite process group per visible device. No serving process or persistent allocation.
set -euo pipefail
: "${ARCHIVE:?archive root}" "${DEST:?result root}"
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
gpu=$1
slot=$2
[[ $gpu =~ ^[0-9]+$ && $slot =~ ^(sanity|32[0-4])$ ]] || exit 2
mkdir -p "$DEST/tmp" "$DEST/runs"
exec 7>"$DEST/$slot.lock"
flock -n 7 || exit 3
export CUDA_VISIBLE_DEVICES="$gpu" HF_HOME="$ARCHIVE/hf_cache" HF_DATASETS_CACHE="$ARCHIVE/hf_cache/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$DEST/tmp" TRITON_CACHE_DIR="$DEST/tmp/triton_$slot" TORCHINDUCTOR_CACHE_DIR="$DEST/tmp/torch_$slot"
py="${EXPERIMENT_PYTHON:-$ARCHIVE/venv/bin/python}"
function check_free_device {
    local used
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    [[ $used =~ ^[0-9]+$ && $used -lt 32 ]] && \
        [[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]] || {
        echo "Device occupied. Leaving other work untouched."; exit 4;
    }
}
function release_device {
    local rc=$?
    trap - EXIT
    date -u
    nvidia-smi -i "$gpu" --query-gpu=index,memory.used,utilization.gpu --format=csv || true
    nvidia-smi -i "$gpu" --query-compute-apps=pid,used_memory --format=csv || true
    echo "$rc" > "$DEST/$slot.exit"
    exit "$rc"
}
trap release_device EXIT
date -u
check_free_device
if [[ $slot == sanity ]]; then
    timeout -k 15 300 "$py" -u "$here/sanity.py" "$DEST" "$ARCHIVE"
else
    (cd "$here" && "$py" -c 'from sanity import versions; versions()')
    "$py" -c 'import sys,json,hashlib,pathlib
p=pathlib.Path(sys.argv[1])
r=json.loads((p/"sanity.json").read_text())
if not r["passed"] or r["manifest"] != hashlib.sha256((p/"pool/qa_pool_manifest.json").read_bytes()).hexdigest(): raise SystemExit("sanity gate")' "$DEST"
    for arm in tokprop_5pct bioqa_50_flat bioqa_50_gzip_max_tilt4x bioqa_50_tfidf_cent_tilt4x bioqa_50_dsir_tilt4x; do
        check_free_device
        extra=()
        if [[ $slot == 320 && $arm == tokprop_5pct ]]; then extra+=(--eval-base); fi
        timeout -k 20 7200 "$py" -u experiments/23*/train_exp23.py --arm "$arm" --seed "$slot" \
            --qa-pool-dir "$DEST/pool" --broad-pool-dir "$ARCHIVE/qwen_pool" --out-dir "$DEST/runs" \
            --tokens 30000000 --micro-batch 4 --grad-accum 8 "${extra[@]}"
    done
fi
