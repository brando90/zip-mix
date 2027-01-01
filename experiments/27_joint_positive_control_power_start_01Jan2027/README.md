# Joint positive-control power, 01-01-2027

Experiment 27 estimates the probability of passing the full positive-control rule for a hypothetical validation comparison of 50% versus 5% uniform biomedical question share. This supplies the joint-gate calculation proposed by [Experiment 26](../26_train_val_calibration_start_31Dec2026/results.md) for prospective planning. See the [preregistration](PREREG.md), [findings](results.md) and [complete counts](power.csv).

## Reproduce offline

Run from the repository root. The reported run used Python 3.11, NumPy 2.2.6 and SciPy 1.16.3. The script takes the pinned aggregate census from Git history on standard input and emits one CSV. It uses the two archived Q0 interval widths after verifying the checksum of the input. The command requires the named Git object to be present locally. No private exports are arguments to the simulator.

```bash
set -o pipefail
study=experiments/27_joint_positive_control_power_start_01Jan2027
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B -m unittest discover -v -s "$study"
git show 68f79b9810281c95427a51cbb42f50c21c959a9e:experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/census.json |
  python3 -B "$study/simulate.py" |
  cmp "$study/power.csv" -
```

The CSV has one row per fixed effect size, hypothetical seed count, archived variance scenario, dependence assumption and nuisance configuration. `joint_pass` counts panels that meet all five criteria. Each `fail_*` column counts marginal failures, and each `only_fail_*` column counts panels that fail only that criterion. `mc95_low` and `mc95_high` give the Wilson interval limits for the simulated pass probability. `simplified_only` and `joint_only` count disagreements with the historical approximation's event on the same draws.

## Remaining eligibility gate

The approved candidate export, protected exclusion index and provenance receipt are pending. The real split remains unopened. When those inputs are available locally and their owner has verified the provenance and coverage, use [Experiment 26's audit command](../26_train_val_calibration_start_31Dec2026/README.md#audit-the-approved-exports). A passing audit allows the owners to consider freezing the input IDs and revisions. Training and any calibration readout still require separate authorization, complete paired cells and the existing eligibility checks. Experiment 25B's failed positive control and the submission hold remain in force.
