# Changelog

All notable changes to this project are documented in this file.
Entries are listed newest-first. Dates are in ISO 8601 (YYYY-MM-DD).

## 2026-08-07 — Implement the five rubric scripts

**Author:** GitHub Copilot

### Summary
Implemented the five numbered scripts that satisfy the course "2. Code
Development" rubric (5 PTS), plus supporting files. All scripts run cleanly and
produce artifacts in `figures/` and `results/`.

### Added
- `01_data_import_and_preprocessing.py` — rubric (i). Justifies why there is no
  external data import (RL: the environment is the data source) and
  demonstrates the preprocessing that exists: observation encoding (1213-dim)
  and action masking (213-dim).
- `02_data_splitting_and_sampling.py` — rubric (ii). Justifies why there is no
  train/test split (RL: on-policy, no static dataset) and defines the held-out
  evaluation protocol (fixed eval seeds never used in training).
- `03_exploratory_data_analysis.py` — rubric (iii). Produces 4 graphs:
  pet health by tier, pet attack by tier, action-space breakdown, and win-rate
  trend across checkpoints. Saved to `figures/`.
- `04_mappo_modeling_and_training.py` — rubric (iv). Documents the MAPPO
  algorithm (shared masked actor + centralized critic + GAE), loads the
  pretrained checkpoint, prints an architecture summary, and optionally
  fine-tunes briefly. MAPPO only (no PPO).
- `05_model_evaluation.py` — rubric (v). Evaluates on held-out seeds: win rate,
  average placement, average reward, action distribution, plus a head-to-head
  comparison vs an earlier checkpoint. Saves to `results/`.
- `data/mappo_1605632.pt` — copied earlier checkpoint for head-to-head
  comparison.

### Verification
- All five scripts run end-to-end without errors.
- 4 PNG graphs produced in `figures/`.
- Evaluation results saved to `results/evaluation_results.json` (primary policy
  wins 80% of head-to-head games vs the earlier checkpoint; diverse action
  distribution, no collapse).
- `pytest sapai/tests/ sapai-gym/tests/` — 171 passed (with
  `PYTHONPATH=sapai:sapai-gym`).

## 2026-08-07 — Initial project scaffold

**Author:** GitHub Copilot

### Summary
Created the self-contained `mappo_super_auto_pets/` course project folder for
the "2. Code Development" rubric. It reuses the existing MAPPO training /
evaluation infrastructure (copied in so the folder is a standalone deliverable)
and organizes the work into the five rubric sections.

### Added
- `_bootstrap.py` — self-contained import setup (adds local `sapai/` and
  `sapai-gym/` to `sys.path`).
- `README.md` — overview, rubric mapping, folder structure, setup, and run
  instructions.
- `requirements.txt` — torch, numpy, matplotlib, tqdm, pettingzoo, gymnasium,
  scikit-learn.
- `CHANGELOG.md` — this file.
- `model.py`, `sapai_model.py` — copied shared modules.
- `sapai/`, `sapai-gym/` — copied local packages (game engine + PettingZoo env).
- `data/mappo_6522880.pt` — copied primary trained MAPPO checkpoint.
- `figures/`, `results/` — output directories for EDA graphs and evaluation
  results.

### Notes
- The active Python environment is conda `base` (the `.venv` referenced in the
  workspace instructions does not exist). Installed `pettingzoo`, `gymnasium`,
  and `scikit-learn` into it.
- The folder is MAPPO-only (no PPO).
