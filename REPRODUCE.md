# Reproduction Notes

## Minimal Environment

The numeric verification script only requires Python 3 and the standard library.

```bash
python scripts/verify_paper2_numbers.py
```

For rerunning the experimental scripts, use a Python environment with:

```text
numpy
pandas
scikit-learn
torch
matplotlib
```

GPU is not required for the archived numeric verification. Small pilot reruns can run on CPU.

## Regenerating Paper-Level Numbers

Run:

```bash
python scripts/verify_paper2_numbers.py
```

Expected output:

```text
docs/numeric_verification_regenerated.md
```

Compare it with:

```text
docs/numeric_verification.md
```

## Rerunning Selected Experiments

The curated data folders contain their corresponding run scripts where available. For example:

```bash
python data/paper2_functional_category_data/results_grid_v229_unsupervised_functional_categories/run_v229_unsupervised_functional_categories.py --mode pilot --device cpu --seeds 1 2 3 4 5 --output_dir rerun_v229
```

The exact runtime depends on hardware and whether the full or pilot configuration is selected.

## Important Interpretation Boundary

The repository is organized to reproduce the paper's controlled evidence chain. It is not a general benchmark suite. Saturated positive results should be read together with the boundary audits, especially the held-out, shuffled-label, random-category, interchange, variable-K, and consequence-noise tests.

