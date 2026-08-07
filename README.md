# MAPPO Super Auto Pets — Reinforcement Learning Modeling Project

## Folder structure

```
mappo_super_auto_pets/
├── _bootstrap.py                     # self-contained import setup (run first)
├── 01_data_import_and_preprocessing.py
├── 02_data_splitting_and_sampling.py
├── 03_exploratory_data_analysis.py
├── 04_mappo_modeling_and_training.py
├── 05_model_evaluation.py
├── model.py                          # MaskedActorCritic (shared actor-critic)
├── sapai_model.py                    # load_model / encode_state / action_mask
├── sapai/                            # local copy of the game engine
├── sapai-gym/                        # local copy of the PettingZoo env
├── data/
│   └── mappo_6522880.pt              # primary trained MAPPO checkpoint
├── figures/                          # EDA graph outputs (PNG)
├── results/                          # evaluation outputs (JSON/CSV)
├── requirements.txt
└── CHANGELOG.md
```

---

## Setup

The folder is self-contained, so you only need the Python packages listed in
`requirements.txt` (torch, numpy, matplotlib, tqdm, pettingzoo, gymnasium,
scikit-learn). The `sapai` and `sapai-gym` packages are **not** pip-installed;
each script calls `import _bootstrap` to add the local copies to `sys.path`.

```bash
# From inside this folder
python -m pip install -r requirements.txt
```

---

## Running the pipeline

Run the scripts in order. Each one prints its results to the console and writes
artifacts to `figures/` or `results/`.

```bash
# i. Data import & preprocessing (justification + obs encoding / action masking)
python 01_data_import_and_preprocessing.py

# ii. Data splitting / sampling (justification + held-out eval protocol)
python 02_data_splitting_and_sampling.py

# iii. EDA — at least 2 graphs (pet stats by tier, action space, win-rate trend)
python 03_exploratory_data_analysis.py

# iv. MAPPO modeling — load the pretrained checkpoint, describe the algorithm,
#     optionally fine-tune briefly
python 04_mappo_modeling_and_training.py --checkpoint data/mappo_6522880.pt

# v. Model evaluation — win rate, avg placement, avg reward, action distribution,
#    head-to-head vs an earlier checkpoint
python 05_model_evaluation.py --checkpoint data/mappo_6522880.pt --games 20
```

---

## Key concepts

- **Observation (1213-dim):** each agent's state is encoded as a fixed-length
  vector: one-hot pet/food/status identities, normalized attack/health/gold/
  turn, and shop contents. See `sapai_model.encode_state`.
- **Action space (213-dim):** a single `Discrete(213)` covering buy/sell/roll/
  combine/reorder/buy_food/end_turn. A boolean **action mask** zeroes out
  invalid actions so the policy can never pick an illegal move.
- **MAPPO:** shared action-masked actor + a centralized critic over the joint
  observation of all live agents. See `04_mappo_modeling_and_training.py`.
- **Evaluation:** held-out games (fixed seeds never used in training) measure
  win rate, average placement, average reward, and the action distribution, plus
  a head-to-head comparison against an earlier checkpoint.
