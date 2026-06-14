# V2.30 Neural Consequence Interface

This package tests whether discovered noisy consequence categories can be absorbed by small neural manager/worker networks.
The true need labels and resource names are not used for training, clustering, worker targets, or manager targets.

Smoke:
```bash
python run_v230_neural_consequence_interface.py --mode smoke --device cpu --seeds 1 2 --output_dir v230_smoke_tmp
```

Pilot/full can use --device cuda if available.
