# V2.29 Codex-Repaired Minimal Implementation

This package tests whether unlabeled consequence vectors can organize experience into functional categories.
Training and clustering do not use true need labels or resource names; those appear only in post-hoc audits.

Smoke:
```bash
python run_v229_unsupervised_functional_categories.py --mode smoke --device cpu --seeds 1 2 --output_dir v229_smoke_tmp
```

Pilot:
```bash
python run_v229_unsupervised_functional_categories.py --mode pilot --device cpu --seeds 1 2 3 4 5 --output_dir v229_pilot
```
