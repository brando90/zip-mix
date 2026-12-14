# Experiment 14: seed x evaluation-block clustered CIs for the Exp09/Exp11 (and Exp13) headline contrasts

Started 12-14-2026 (about 11:00 PM PST on 12-13). CPU-only analysis of existing receipts; no training.

**Why.** All earlier CIs resample training seeds with the eval blocks fixed (122 PubMed / 125 legal / 127 code target blocks; ~505 broad). A reviewer can object that the eval set is a sample too. Here each contrast is D[seed, block] = NLL_A − NLL_B on identical fresh eval_window2 blocks (all blocks are 128 tokens, so the block mean equals the reported token mean), and we report seed-only, block-only and two-way (seed x block, pigeonhole) bootstrap 95% CIs (20,000 draws, numpy default_rng(0)).

**Run.** On skampere1 (where heldout_nll.npz lives):
```
python3 clustered_ci.py --set pubmed_exp09 EXP09 <workdir>/experiments/09_.../runs \
  --set legal_exp11 EXP11 <workdir>/experiments/11_.../runs/legal_patent \
  --set code_exp11 EXP11 <workdir>/experiments/11_.../runs/code_qa --out results
```
Means reproduce the analysis.json values of Exp09/Exp11 exactly (a built-in consistency check).

**Table:** [results/clustered_ci.md](results/clustered_ci.md) (JSON in results/clustered_ci.json).

## Summary
- Every target-side headline survives the two-way CI: within-domain tilt vs token-proportional (PubMed −0.034 [−0.043, −0.024], legal −0.032 [−0.044, −0.021], code −0.030 [−0.044, −0.016]); Zip-Mix tilt on DoGE vs DoGE (PubMed −0.018 [−0.029, −0.006], legal −0.030 [−0.042, −0.019], code −0.034 [−0.050, −0.019]); ranked vs shuffled (all exclude 0).
- The ties stay ties: PubMed Zip-Mix vs TF-IDF tilt +0.002 [−0.006, +0.010]; code G3 −0.003 [−0.023, +0.014]; CR bins vs domain-matched include 0 on all three targets (code +0.010 [−0.001, +0.022]).
- Legal TF-IDF advantage survives: G3 +0.0235 [+0.0048, +0.0421].
- PubMed broad guard: +0.0089 widens to [+0.0020, +0.0158], so the guard failure is clearer under two-way resampling. Legal broad +0.0027 [−0.0040, +0.0093] stays inside +0.010; code broad −0.0057 [−0.0106, −0.0007].
- Block-only CIs are typically 1.5–4x wider than seed-only CIs: the eval set, not the seed count, is now the main source of uncertainty for small contrasts.

