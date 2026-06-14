# V2.29B Noisy Consequence Functional Category Discovery

This package tests whether noisy, continuous, side-effect-bearing bodily consequence vectors can organize experience into functional categories.
Training and clustering do not use true need labels or resource names; those appear only in post-hoc audits.

Smoke:
```bash
python run_v229b_noisy_consequence_categories.py --mode smoke --device cpu --seeds 1 2 --output_dir v229b_smoke_tmp
```

Pilot:
```bash
python run_v229b_noisy_consequence_categories.py --mode pilot --device cpu --seeds 1 2 3 4 5 --output_dir v229b_pilot
```
