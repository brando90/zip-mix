# Pre-Registered Quantitative Predictions — Experiment 04 Version 3 (`expt_v3`)

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/04_validation_guided_zipmix/expt_v3/PREDICTIONS.md>

**As of:** 12-01-2026 (written and fixed before any `expt_v3` smoke or measured training run)

**TLDR:** Pre-registered numerical predictions and `ml-research-practice.md` measurement contract for all `4` methods across `12` fresh seeds (`6..17`, `48` runs) on held-out `fresh_target` (`eval_window2.npz`, `n = 122` blocks) and `fresh_broad` (`eval_window2.npz`, `n = 508` blocks), derived solely from `expt_v2` (`seeds 0..5`) and `train.npz` probability diagnostics (`no LLM, python on skampere1`).

## 1. Measurement contract (`ml-research-practice.md`, committed before running)

| Metric / check | Code path | Oracle / ideal limit | Intended behavior (`expt_v3`) | Literal compliance / invariant | Degenerate / negative control | Baseline (`token_proportional`) |
|---|---|---|---|---|---|---|
| Joint `(domain, bucket)` mass error (`within_domain_conditional` vs `token_proportional`) | `expt_v2/train.py:sampling_probabilities` | `0.0` | `< 1e-16` across all `62` nonempty strata | Exact `mask.mean()` per stratum (`14.8289%` PubMed) | Constant-score stratum -> `z_in = 0` (uniform within stratum) | `0.0` (`14.8289%` PubMed) |
| Domain-marginal mass error (`zipmix_domain_bin` vs `domain_matched_zipmix`) | `expt_v2/train.py:sampling_probabilities` | `0.0` | `< 1e-15` across all `10` domains | Exact `38.7701%` PubMed, `0.2859%` `DM Mathematics` | Uniform within each domain removes bin signal | `23.94` pp lower PubMed mass |
| Held-out `fresh_target` NLL (`eval_window2.npz`, `n = 122`, nats/token, lower is better) | `expt_v2/train.py:evaluate` | `< 4.82` (high-PubMed exposure) | `within_domain_conditional`: `~5.15–5.19` (`-0.025` to `-0.036` vs baseline) | Evaluated once after `2,048` steps (`8,388,608` tokens); zero early stopping | Untrained init: `~ln(8192) = 9.011`; constant-score tilt: `0.000` diff vs baseline | `~5.18–5.22` nats/token |
| Held-out `fresh_broad` NLL (`eval_window2.npz`, `n = 508`, nats/token, lower is better) | `expt_v2/train.py:evaluate` | `~4.88` (compact `doge` in `expt_v2`) | `within_domain_conditional`: `~4.90–4.94` (`-0.003` to `+0.005` vs baseline) | Identical `8` non-PubMed domain exposures to `token_proportional` | `zipmix_domain_bin` starves `DM Math` (`0.29%`) -> `+0.23` to `+0.26` regression | `~4.90–4.94` nats/token |
| Primary paired contrast $\Delta_s = \text{wdc} - \text{tok}$ on `fresh_target` (`12` fresh seeds `6..17`) | `expt_v3/analyze.py:paired_summary` | `< -0.030` | `-0.025` to `-0.036` nats/token (`10/12`–`12/12` negative, 20k-boot CI `< 0`, sign `p <= 0.0386`) | Resampling unit = `training_seed` (`n = 12`, `B = 20,000`) | Uninformative rank order -> `0.000` to `+0.006` (mild `N_eff = 86.57%` penalty) | `0.000` (anchor) |

## 2. Quantitative predictions by method (`cuda`/`bf16`, `12` fresh seeds `6..17`)

Switching from Apple Silicon MPS `fp32` (`expt_v2`) to NVIDIA A100 `bf16` autocast (`expt_v3`) may shift absolute NLL levels uniformly by `±0.02` nats/token while preserving paired within-seed differences:

| Method | PubMed mass | Predicted `fresh_target` NLL (nats/token) | Predicted `fresh_target` diff vs `token_proportional` | Predicted `fresh_broad` diff vs `token_proportional` | Role in `expt_v3` |
|---|---:|---|---|---|---|
| `token_proportional` | `14.8289%` | `5.18` to `5.22` | `0.000` (anchor) | `0.000` (anchor: abs `4.90` to `4.94`) | Primary baseline |
| `within_domain_conditional` | `14.8289%` | `5.15` to `5.19` | **`-0.025` to `-0.036`** (`10/12`–`12/12` seeds `< 0`) | **`-0.003` to `+0.005`** (within `<= +0.010` guardrail) | Primary candidate (`m = 1`) |
| `domain_matched_zipmix` | `38.7701%` | `4.80` to `4.84` | `-0.370` to `-0.400` (`12/12` seeds `< 0`) | `+0.225` to `+0.250` (`12/12` seeds `> 0`) | Domain-marginal control |
| `zipmix_domain_bin` | `38.7701%` | `4.80` to `4.84` | `-0.370` to `-0.400` (`-0.005` to `+0.005` vs `domain_matched_zipmix`) | `+0.230` to `+0.255` (`+0.002` to `+0.010` vs `domain_matched_zipmix`) | Joint `(domain, bin)` reference |

## 3. Pre-registered gate call and falsification criteria

- **Primary gate (`within_domain_conditional` minus `token_proportional` on `fresh_target`, `m = 1`):** Predicted **`SUPPORTED`**.
- **Reference check (`zipmix_domain_bin` minus `domain_matched_zipmix` on `fresh_target`, descriptive):** Predicted **null** (`95%` 20,000-draw seed-bootstrap CI straddling `0.0`), replicating `expt_v2`'s counterevidence that `zipmix_domain_bin`'s `-0.386` target NLL reduction comes from `38.77%` PubMed domain exposure rather than within-domain compression-bin weighting.
- **What would falsify our primary prediction:** If `expt_v2`'s `6/6` negative seeds (`p = 0.03125`) were a `1-in-32` seed fluke or an MPS `fp32` quirk, the `12` fresh `bf16` seeds `6..17` will pull $\bar{\Delta}_{\text{fresh\_target}}$ above `-0.015` nats/token or show `>= 3/12` positive seeds (`sign-test p >= 0.146`), landing plainly in **`NOT_ESTABLISHED`** or **`NOT_SUPPORTED`**. Any non-`SUPPORTED` outcome will be reported with equal prominence and zero threshold retuning.
