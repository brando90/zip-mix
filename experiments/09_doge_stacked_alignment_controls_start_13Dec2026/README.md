# Experiment 09: DoGE-stacked compression tilt and alignment-signal controls

**Doc link:** <https://github.com/brando90/zip-mix/blob/main/experiments/09_doge_stacked_alignment_controls_start_13Dec2026/README.md>

**TLDR:** Tests whether the within-domain Zip-Mix tilt still lowers held-out target NLL when stacked on compact DoGE (versus DoGE and a shuffled-rank control), and whether compression alignment beats a TF-IDF alignment built from the same 64 development blocks. 9 arms x 16 fresh seeds (26..41) on skampere1. Protocol and predictions: [PREREG.md](PREREG.md). Results: [results.md](results.md) once the runs finish.

Files: train.py (sampling rules; imports the Experiment 08 / expt_v2 trainer unchanged), analyze.py (paired seed bootstrap, sign test, Holm, frozen verdict), test_exp09.py (13 CPU tests), config.json and config_shard0..3.json.

