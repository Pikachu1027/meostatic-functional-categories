# From Bodily Consequences to Functional Categories in a Minimal Homeostatic Agent

This repository contains the reproducibility package for the manuscript:

**From Bodily Consequences to Functional Categories in a Minimal Homeostatic Agent**

The paper studies a controlled minimal-agent setting in which body-state deficits are not given as explicit labels. Instead, the agent receives observable action consequences. The central question is whether functional categories can be discovered from those consequences, then used as compact control variables for downstream behavior.

## What This Repository Contains

- `manuscript/`: submitted manuscript and supplementary Word documents.
- `docs/`: Markdown source notes, data manifest, and numeric verification notes.
- `figures/`: figure files used in the manuscript.
- `data/`: CSV and JSON result files used for the reported tables and checks.
- `scripts/`: scripts for regenerating selected metrics and follow-up audits.

## Main Claims Supported Here

This repository supports a narrow claim:

1. In a controlled minimal homeostatic task, unlabeled action consequences can be clustered into functional categories.
2. Those categories can support downstream behavior when connected to a compact interface.
3. Interchange, shuffled-label, held-out, variable-K, and consequence-noise audits define the boundary of that mechanism.

It does **not** claim open-ended natural language emergence, phenomenal consciousness, or spontaneous self-state interfaces in current large language models.

## Quick Verification

From the repository root:

```bash
python scripts/verify_paper2_numbers.py
```

This regenerates:

```text
docs/numeric_verification_regenerated.md
```

The regenerated file should match the key values reported in `docs/numeric_verification.md`.

## Data Layout

The curated data are stored under:

```text
data/paper2_functional_category_data/
```

Key result directories:

- `results_grid_v226_hindsight_affordance_replay/`
- `results_grid_v229_unsupervised_functional_categories/`
- `results_grid_v229b_noisy_consequence_categories/`
- `results_grid_v230_neural_consequence_interface/`
- `results_grid_v231_heldout_resource_generalization/`
- `results_grid_v232_presubmission_strengthening/`

## Reproducibility Status

The included CSV/JSON files are the primary archived outputs used to regenerate the paper-level numbers. Some scripts are included for transparency and reruns, but the paper should be interpreted from the archived outputs unless a rerun environment is explicitly matched.

## AI Assistance Disclosure

AI-assisted coding and drafting tools were used during development. No AI system is an author. The human author directed the study, reviewed all outputs, selected the claims, and takes responsibility for the manuscript and archived materials.

