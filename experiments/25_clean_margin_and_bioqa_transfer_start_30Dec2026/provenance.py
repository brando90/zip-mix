"""Read only recorded metadata. Missing version fields stay missing."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
archive = {}
for d in sorted(root.iterdir()):
    if not d.is_dir():
        continue
    info = json.loads((d / "metrics.json").read_text())
    if info["status"] != "complete":
        raise ValueError(d.name)
    archive[d.name] = {k: info.get(k) for k in (
        "arm", "seed", "model_id", "transformers_version", "torch_version",
        "nll_reduction_dtype", "exact_qwen_tokens_trained")}
    archive[d.name]["sha256"] = {n: hashlib.sha256((d / n).read_bytes()).hexdigest()
                                 for n in ("metrics.json", "heldout_nll.npz", "downstream_preds.npz")}
if len(archive) != 16 or "base_unmodified" not in archive:
    raise ValueError("Expected 15 cells plus base")
print(json.dumps(archive, indent=2))
