"""Training-only smoke checks. Discard the model and start every fitted arm from base."""
import hashlib
import json
from pathlib import Path
import sys

import datasets
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("23_*"))))
import train_exp23 as trainer


def versions():
    spec = json.loads((HERE / "manifest.json").read_text())
    actual = (torch.__version__, transformers.__version__, datasets.__version__,
              torch.cuda.get_device_name(0))
    if tuple(spec[k] for k in ("torch", "transformers", "datasets", "gpu")) != actual:
        raise ValueError(f"unexpected runtime {actual}")
    return spec


def main(dest, archive):
    spec = versions()
    pool = dest / "pool"
    man, digest = trainer.verify_inputs(pool, archive / "qwen_pool", spec["model"])
    sub = np.load(pool / "bioqa_subdom.npy")
    rows = np.load(pool / "bioqa_tokens.npy", mmap_mode="r")
    n = man["broad_pool_audit"]["clean_broad_chunks"]
    schedules = {}
    with np.load(pool / "bioqa_scores.npz", allow_pickle=False) as scores:
        for seed in spec["seeds"]:
            for arm in spec["arms"]:
                source, idx, diag = trainer.build_arm_schedule(arm, sub, n, scores, 58592, seed)
                k = 1465 if arm == "tokprop_5pct" else 14648
                if (diag["subdom_counts_trained"] != {"0": k, "1": k}
                        or len(np.unique(idx[source == 0])) != 58592 - 2*k
                        or len(np.unique(idx[source == 1])) != 2*k):
                    raise ValueError("schedule mismatch")
                schedules[f"{arm}_seed{seed}"] = hashlib.sha256(source.tobytes()+idx.tobytes()).hexdigest()
    # Training rows only. Compare a constant distribution, blank context and correct prefixes.
    torch.manual_seed(320)
    model = AutoModelForCausalLM.from_pretrained(spec["model"], torch_dtype=torch.bfloat16).to("cuda")
    ids = torch.tensor(rows[[0, 1, -2, -1]].astype(np.int64), device="cuda")
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        blank = float(model(input_ids=torch.zeros_like(ids), labels=ids).loss)
        start = float(model(input_ids=ids, labels=ids).loss)
        repeat = float(model(input_ids=ids, labels=ids).loss)
    model.gradient_checkpointing_enable()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(.9,.95), weight_decay=.1)
    trace = []
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, labels=ids).loss
        trace.append(float(loss.detach()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    uniform = float(np.log(model.config.vocab_size))
    ok = bool(0 < start < min(uniform, blank) and abs(start-repeat) < .001
              and np.isfinite(trace).all() and trace[-1] < trace[0])
    report = dict(manifest=digest, schedules=schedules, initial=start, repeat=repeat,
                  uniform=uniform, blank=blank, training_loss=trace, passed=ok,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (dest / "sanity.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print({k: v for k, v in report.items() if k != "schedules"})
    if not ok:
        raise ValueError("training smoke check failed")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
