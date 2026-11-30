# Project: zip-mix

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/AGENTS.md>

**TLDR:** Refresh and follow the shared agent rules. Zip-Mix is an experimental validation-guided training-data mixture project. Put work in numbered experiment folders on `main`, and keep hypotheses separate from measured generalization. `AGENTS.md` and `CLAUDE.md` are byte-identical.

## Start here

At each new non-trivial task, refresh and read `~/agents-config/INDEX_RULES.md`, then follow only the rules that task triggers:

```bash
if [ -d "$HOME/agents-config/.git" ]; then git -C "$HOME/agents-config" pull --ff-only
else git clone https://github.com/brando90/agents-config.git "$HOME/agents-config"; fi
```

If GitHub or the home clone is unavailable, read <https://raw.githubusercontent.com/brando90/agents-config/main/INDEX_RULES.md> and the linked rule files the task needs. Then read this file, [`README.md`](README.md), and [`experiments/README.md`](experiments/README.md).

When `brando90/agent-sync` is available, read `PRIORITIES.md`, `coding/STATE.md`, and the tail of `coding/log.md` at task start, and append one log line at task end ([Rule 71](https://github.com/brando90/agents-config/blob/main/rules/services.md)).

## 1. What this repository is

Zip-Mix tests whether a small validation set can choose a pretraining or fine-tuning mixture by compression alignment, before expensive training. That statement is the hypothesis. Measured outcomes live in [`README.md`](README.md) and [`experiments/README.md`](experiments/README.md). A screening run that finishes does not by itself change claims in `paper_latex_and_notes/`. Before editing paper prose, load `~/agents-config/writing/ml_research/ml_research_writing.md` ([Rule 13](https://github.com/brando90/agents-config/blob/main/rules/writing.md)).

Layout, as of 11-30-2026:

- `experiments/` holds each study's code, protocol, manifests, runbooks, and results. There is no shared `src/` package.
- `paper_latex_and_notes/` holds the Data-centric Machine Learning Research (DMLR) draft in `DMLR_2026_CompelZipMix/` and the International Conference on Learning Representations (ICLR) draft in `ICLR_2025_CompelZipMix/`.
- Raw corpora, model weights, checkpoints, and private host details stay gitignored or in an explicitly linked private store.
- Do not add a new root directory. New experiment material goes under `experiments/`.

## 2. Experiment folders on `main`

Prefer a numbered experiment folder on `main` over a Git branch, pull request, or GitHub issue ([Rule 39](https://github.com/brando90/agents-config/blob/main/rules/research.md), [Rule 81](https://github.com/brando90/agents-config/blob/main/rules/maintenance.md)). After `git fetch` and a fast-forward check, commit and push straight to `origin/main`.

Existing homes keep their current names. Do not rename them, and do not collapse the two Experiment 07 homes into one:

- `experiments/00_related_work` through `experiments/06_contrastive_validation_zipmix`
- `experiments/07_training_calibration` (the completed calibration study)
- `experiments/07_calibrated_conditional_sft_zipmix` (the second implementation and its 10-21-2026 debug)

A continuation stays in its existing home. A changed setup inside that home uses the next `expt_vN/` directory. A newly authorized distinct experiment takes the next free number and the name `experiments/NN_<setup>_start_<DDMonYYYY>/`, with the date in America/Los_Angeles ([Rule 88](https://github.com/brando90/agents-config/blob/main/rules/research.md)). Add `_end_<DDMonYYYY>` only when archiving. Never reuse or overwrite an existing folder.

Keep that experiment's `README.md`, `PROTOCOL.md`, prompts, scripts, manifests, configs, logs, and live `results.md` in the same folder. Update [`experiments/README.md`](experiments/README.md) in the same commit. `experiments/STATUS.md` does not exist; do not create a second index.

If a tool forces a non-`main` branch, inspect `git diff origin/main...<branch>` before merging so unique work is kept. Merge into `main` without force-push, verify the merged tip is an ancestor of `origin/main`, and delete the merged branch. When the branch content is already on `main` in a later form, record that and delete the branch only after the comparison. Leave other owners' healthy remote jobs running.

Stage with explicit pathspecs (`git add -- <paths>`). Leave `.gitignore` unchanged unless Brando asks. Preserve unrelated staged and unstaged work. Credentials never enter Git.

## 3. Method definitions

Use these names exactly.

- **Zip-Mix** is the historical draft: maximum similarity over development examples.
- **ZIP-FIT** is the published algorithm (arXiv:2410.18194): mean similarity. The runnable pretraining screen also weights equal-length token blocks by their mass, and that extension is labeled as such.
- **DoReMi** (Domain Reweighting with Minimax Optimization) trains a reference model and reweights by excess loss. A run that reweights by raw loss is a different method and is labeled as raw-loss reweighting.
- **DoGE** (Domain Reweighting with Generalization Estimation) aligns gradients with a target development distribution.
- A compact local adaptation is labeled as a compact adaptation. A paper-scale reproduction is a separate claim and needs the comparison the protocol named.
- The final training-token budget is one number. End-to-end compute is reported separately and includes reference models, proxy models, scoring, and tuning.
- Training, development, and evaluation records stay separate. Evaluation scores do not update a frozen mixture, a training budget, or a stopping rule.
- The full method-by-seed manifest is frozen before training. Missing and failed cells stay in the denominator. Uncertainty is reported across independent training seeds.

## 4. Result clarity

Every reported number states the split (`train`, development/validation, or held-out `test`), the count, the metric name and definition, the units, which direction is better, and, for a difference, the subtraction order in words. The usual metrics here are held-out negative log-likelihood in nats per token (lower is better; perplexity is its exponential) and benchmark accuracy in percentage points.

Uncertainty uses the interval type recorded in the protocol, the pairing unit (usually the training seed), and the named test. A script in the repository must be able to regenerate the number. Read settings from the protocol, config, or result file. Write `unknown` only after searching those named paths.

Call `ax.grid(True)` on Matplotlib data subplots. Leave frozen result files unchanged. Create live `results.md` when a long run starts, and `CKPT_<task>.md` for a dispatched run ([Rules 37 and 44](https://github.com/brando90/agents-config/blob/main/rules/research.md)).

## 5. Verification

Deterministic checks always run. A model review runs only when Brando explicitly requests a tier (light, mid, or mega quality assurance).

When Python under an experiment changes, run the tests named in that experiment's README. Current entry points, from the repository root:

- `python -m pytest -q experiments/04_validation_guided_zipmix/expt_v1/test_train.py`
- `python -m pytest -q experiments/04_validation_guided_zipmix/expt_v2/test_train.py`
- `python -m pytest -q experiments/05_validation_guided_sft/expt_v2/`
- `python -m pytest -q experiments/06_contrastive_validation_zipmix/`
- `python -m pytest -q experiments/07_training_calibration/expt_v1/test_calibration.py`
- `python -m pytest -q -p no:langsmith experiments/07_calibrated_conditional_sft_zipmix/expt_v1/test_exp07.py`

Before pushing instruction edits, `cmp -s CLAUDE.md AGENTS.md` must succeed and `git diff --check` must be empty. A semantic edit under `paper_latex_and_notes/` rebuilds that draft's PDF in the same commit ([Rule 35](https://github.com/brando90/agents-config/blob/main/rules/writing.md)). Study commands and dependencies live in the study README. This file does not authorize a corpus-scale training run.
