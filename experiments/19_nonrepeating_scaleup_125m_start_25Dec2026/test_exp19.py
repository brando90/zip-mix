"""Unit tests for Experiment 19 non-repeating sampler, 124M architecture, and decontamination."""
from __future__ import annotations

import numpy as np
import pytest

from train_125m import GPT2CausalLM, count_params, sample_without_replacement_es, within_domain_tilted_weights
from prepare_nonrepeating import extract_13grams


def test_gpt2_124m_param_count():
    import torch
    m = GPT2CausalLM(vocab_size=50257, seq_len=512, d_model=768, n_layers=12, n_heads=12, d_ff=3072)
    n = count_params(m)
    assert 123_000_000 <= n <= 126_000_000, f"Unexpected 124M param count: {n}"
    # Verify non-contiguous target slice forward+loss works cleanly
    tiny = GPT2CausalLM(vocab_size=100, seq_len=16, d_model=32, n_layers=1, n_heads=2, d_ff=64)
    x = torch.randint(0, 100, (2, 16))
    _, loss = tiny(x[:, :-1], x[:, 1:])
    assert torch.isfinite(loss)


def test_efraimidis_spirakis_zero_repetition_and_weight_monotone():
    n = 10000
    domain = np.repeat(np.arange(4), n // 4)
    scores = np.linspace(0.0, 1.0, n)
    w = within_domain_tilted_weights(domain, scores, np.ones(4), tilt_ratio=4.0)
    assert np.isclose(w.sum(), 1.0)
    chosen = sample_without_replacement_es(w, k=4000, seed=200)
    assert len(chosen) == 4000
    assert len(np.unique(chosen)) == 4000
    # Higher-scored chunks should be selected more frequently within every domain
    for d in range(4):
        dom_mask = domain == d
        chosen_d = chosen[domain[chosen] == d]
        assert scores[chosen_d].mean() > scores[dom_mask].mean() + 0.015


def test_efraimidis_spirakis_rejects_oversampling():
    w = np.ones(100) / 100.0
    with pytest.raises(ValueError, match="Cannot sample"):
        sample_without_replacement_es(w, k=101, seed=200)


def test_13gram_decontamination_detects_overlap():
    eval_text = "Randomized clinical trials demonstrate statistically significant improvement in survival among patients receiving combination therapy."
    train_text = "In this review, randomized clinical trials demonstrate statistically significant improvement in survival among patients receiving combination therapy for stage III disease."
    clean_text = "Python list comprehensions provide a concise way to create lists from iterable objects in functional programming."
    eg = extract_13grams(eval_text)
    assert len(eg) >= 1
    assert len(extract_13grams(train_text) & eg) >= 1
    assert len(extract_13grams(clean_text) & eg) == 0
