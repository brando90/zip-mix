# Training and validation calibration, 12-31-2026

Experiment 26 prepares a new split for a future paired calibration of uniformly sampled 50% versus 5% biomedical question mixtures. See the [preregistration](PREREG.md), [export contract](PROTOCOL.md) and [planning results](results.md). The real split is pending approved inputs. The submission hold remains in effect.

## Reproduce locally

Run from the repository root with Python 3.11 or later. The implementation uses the standard library.

```bash
study=experiments/26_train_val_calibration_start_31Dec2026
python3 -B -m unittest discover -v -s "$study"

set -o pipefail
git show 68f79b9810281c95427a51cbb42f50c21c959a9e:experiments/25_clean_margin_and_bioqa_transfer_start_30Dec2026/results/census.json |
  python3 -B "$study/calibrate.py" power
```

The unit tests generate ordinary synthetic questions, including all 8,213 required exclusion identities. The `power` command calculates planning scenarios from the pinned census aggregate for uniform 50% minus 5%.

## Audit the approved exports

With `ZIPMIX_WAVE5_INPUT_DIR` set to the directory containing the three local exports described in the [protocol](PROTOCOL.md), run from the repository root.

```bash
study=experiments/26_train_val_calibration_start_31Dec2026
approved_dir="${ZIPMIX_WAVE5_INPUT_DIR:?set to the directory containing the approved Wave 5 exports}"
python3 -B "$study/calibrate.py" audit \
  --candidates "$approved_dir/candidates.jsonl" \
  --protected "$approved_dir/protected.jsonl" \
  --provenance "$approved_dir/provenance.json"
```

The command prints one JSON receipt. A passing audit lists validation origin IDs. Training consists of the candidate IDs outside that list. A blocked audit exits with status 1 and emits no assignments. A successful synthetic receipt has status `synthetic_checks_passed`. An owner-approved input that passes the implemented checks has status `input_checks_passed`.

Keep the exports and assigned IDs in their approved local location. The audit receipt is input evidence only. Training would require separate authorization, a complete frozen run manifest and all existing eligibility checks.
