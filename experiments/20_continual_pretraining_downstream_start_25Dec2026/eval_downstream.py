#!/usr/bin/env python3
"""Deterministic length-normalized log-likelihood MCQ evaluator for Experiment 20.

Evaluates:
- Biomedical target: PubMedQA (1,000), MedMCQA val (1,000), MMLU-Biomedical (6 subjects, 1,089)
- General retention: ARC-Challenge test (1,172), HellaSwag val (1,000)

Saves per-item boolean correctness arrays for exact two-way (seed x item) bootstrap CIs.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

from datasets import load_dataset
import numpy as np
import torch
import torch.nn.functional as F

MMLU_BIO_SUBJECTS = [
    "anatomy",
    "clinical_knowledge",
    "college_biology",
    "college_medicine",
    "medical_genetics",
    "professional_medicine",
]


def load_benchmarks(max_medmcqa: int = 1000, max_hellaswag: int = 1000) -> dict[str, list[dict]]:
    """Load deterministic benchmark items as list of {'prompt': str, 'choices': list[str], 'label': int}."""
    benches: dict[str, list[dict]] = {}

    # 1. PubMedQA (pqa_labeled, 1000 items)
    ds_pq = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    label_map = {"yes": 0, "no": 1, "maybe": 2}
    pq_items = []
    for ex in ds_pq:
        ctx = " ".join(ex["context"]["contexts"])[:1200]
        prompt = f"Abstract: {ctx}\nQuestion: {ex['question']}\nAnswer:"
        pq_items.append({"prompt": prompt, "choices": [" yes", " no", " maybe"], "label": label_map[ex["final_decision"]]})
    benches["pubmedqa"] = pq_items

    # 2. MedMCQA validation (first 1000)
    ds_mm = load_dataset("openlifescienceai/medmcqa", split="validation")
    mm_items = []
    for i, ex in enumerate(ds_mm):
        if i >= max_medmcqa:
            break
        prompt = f"Question: {ex['question']}\nAnswer:"
        choices = [f" {ex['opa']}", f" {ex['opb']}", f" {ex['opc']}", f" {ex['opd']}"]
        mm_items.append({"prompt": prompt, "choices": choices, "label": int(ex["cop"])})
    benches["medmcqa"] = mm_items

    # 3. MMLU-Biomedical (6 subjects)
    mmlu_items = []
    for subj in MMLU_BIO_SUBJECTS:
        ds_m = load_dataset("cais/mmlu", subj, split="test")
        for ex in ds_m:
            prompt = f"Question: {ex['question']}\nAnswer:"
            choices = [f" {c}" for c in ex["choices"]]
            mmlu_items.append({"prompt": prompt, "choices": choices, "label": int(ex["answer"])})
    benches["mmlu_biomedical"] = mmlu_items

    # 4. ARC-Challenge test
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items = []
    for ex in ds_arc:
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        if ex["answerKey"] not in labels:
            continue
        prompt = f"Question: {ex['question']}\nAnswer:"
        choices = [f" {t}" for t in texts]
        arc_items.append({"prompt": prompt, "choices": choices, "label": labels.index(ex["answerKey"])})
    benches["arc_challenge"] = arc_items

    # 5. HellaSwag validation (first 1000)
    ds_hs = load_dataset("Rowan/hellaswag", split="validation")
    hs_items = []
    for i, ex in enumerate(ds_hs):
        if i >= max_hellaswag:
            break
        prompt = f"{ex['ctx']}"
        choices = [f" {e}" for e in ex["endings"]]
        hs_items.append({"prompt": prompt, "choices": choices, "label": int(ex["label"])})
    benches["hellaswag"] = hs_items

    return benches


@torch.no_grad()
def score_choice_batch(model, tokenizer, prompt_ids: list[int], choice_ids_list: list[list[int]], device: str, max_len: int = 512) -> int:
    """Return index of choice with highest length-normalized log-likelihood."""
    best_idx = 0
    best_score = -1e18
    for c_idx, c_ids in enumerate(choice_ids_list):
        if not c_ids:
            continue
        p_trim = prompt_ids[-(max_len - len(c_ids)) :] if len(prompt_ids) + len(c_ids) > max_len else prompt_ids
        seq = p_trim + c_ids
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
            logits = model(inp).logits[0]  # (T, V)
        start = len(p_trim) - 1
        end = len(seq) - 1
        target = torch.tensor(c_ids, dtype=torch.long, device=device)
        log_probs = F.log_softmax(logits[start:end].float(), dim=-1)
        tok_ll = log_probs[torch.arange(len(c_ids), device=device), target]
        norm_ll = float(tok_ll.mean().item())
        if norm_ll > best_score:
            best_score = norm_ll
            best_idx = c_idx
    return best_idx


@torch.no_grad()
def evaluate_all_benchmarks(model, tokenizer, benches: dict[str, list[dict]], device: str = "cuda") -> tuple[dict[str, float], dict[str, np.ndarray]]:
    model.eval()
    summary: dict[str, float] = {}
    preds_map: dict[str, np.ndarray] = {}
    for bname, items in benches.items():
        t0 = time.time()
        correct = np.empty(len(items), dtype=np.bool_)
        for i, item in enumerate(items):
            p_ids = tokenizer.encode(item["prompt"], add_special_tokens=False)
            if not p_ids:
                p_ids = [tokenizer.bos_token_id or 0]
            c_ids_list = [tokenizer.encode(c, add_special_tokens=False) for c in item["choices"]]
            pred = score_choice_batch(model, tokenizer, p_ids, c_ids_list, device=device)
            correct[i] = (pred == item["label"])
        acc = float(correct.mean() * 100.0)
        summary[bname] = round(acc, 4)
        preds_map[bname] = correct
        print(f"    [eval] {bname} (n={len(items)}): {acc:.2f}% ({time.time()-t0:.1f}s)", flush=True)

    summary["biomedical_macro_pp"] = round(float(np.mean([summary["pubmedqa"], summary["medmcqa"], summary["mmlu_biomedical"]])), 4)
    summary["general_macro_pp"] = round(float(np.mean([summary["arc_challenge"], summary["hellaswag"]])), 4)
    model.train()
    return summary, preds_map
