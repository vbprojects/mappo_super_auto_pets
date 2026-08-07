"""
01_data_import_and_preprocessing.py
===================================
Rubric section (i): Data import and preprocessing (1 PT).

WHY THERE IS NO EXTERNAL DATA IMPORT
------------------------------------
This is a REINFORCEMENT LEARNING project, not a supervised-learning project.
There is no static dataset to import from a CSV / database / API. Instead, the
"data" is the *game environment itself*: the agent interacts with the
`SuperAutoPetsParallelEnv` (a PettingZoo multi-agent environment) and receives
an observation vector at every step. The environment is the data source, and
the agent's experience (state -> action -> reward -> next state) is generated
on the fly during training and evaluation.

Consequently, there is no file-based data import step. What the project DOES
have is a well-defined PREPROCESSING pipeline that turns the raw game state
(a `sapai.Player` object) into the fixed-length numeric observation vector and
the boolean action mask that the MAPPO policy consumes. That preprocessing is
demonstrated below.

WHAT PREPROCESSING EXISTS
-------------------------
1. Observation encoding (`sapai_model.encode_state` -> 1213-dim uint8 vector):
   - Team pets: one-hot pet identity (84), normalized attack/health, one-hot
     status.
   - Shop pets (padded to 6) and shop foods (padded to 2): one-hot identity +
     normalized stats/cost.
   - Scalar context: wins/10, lives/10, gold/20, turn/25, shop_attack/20.
   - Padding with "pet-none" / "food-none" placeholders keeps the vector a
     FIXED length regardless of how many pets/foods are actually present.
2. Action masking (`sapai_model.action_mask` -> 213-dim bool vector):
   - The action space is a single `Discrete(213)`. Many actions are invalid in
     a given state (e.g. you cannot buy a pet you cannot afford, or sell an
     empty slot). The mask marks valid actions True and invalid actions False,
     so the policy can never select an illegal move.
3. Normalization: attack/health are divided by 50, gold by 20, turn by 25,
   wins/lives by 10 — all scalar features are scaled into [0, 1].

This script prints a summary of the observation encoding and action masking,
and verifies the shapes and value ranges.

Usage:
    python 01_data_import_and_preprocessing.py
"""

import _bootstrap  # noqa: F401  (self-contained import setup)

import numpy as np

from sapai import Player
from sapai_model import encode_state, action_mask, avail_actions, action_to_label
from sapai_gym import SuperAutoPetsParallelEnv

PACK = "TurtlePack"


def sample_player(turn: int, seed: int = 42):
    """Return a fresh Player whose shop is rolled for the requested turn.

    Mirrors the dashboard's state sampler: a fresh Player starts at turn 1
    with the shop already rolled; we advance to the requested turn, updating
    the shop rules (tiers/slots) and resetting gold each turn.
    """
    rng = np.random.RandomState(seed)
    state = rng.get_state()
    seed_state = (state[0], list(state[1]), state[2], state[3], state[4])
    player = Player(pack=PACK, turn=1, default_gold=10, seed_state=seed_state)
    while player.turn < turn:
        player.turn += 1
        player.shop.turn += 1
        player.shop.update_shop_rules()
        player.gold = player.default_gold
    return player


# ---------------------------------------------------------------------------
# 1. Observation encoding
# ---------------------------------------------------------------------------
def demonstrate_observation_encoding():
    """Encode a sampled Player state and summarize the observation vector."""
    print("=" * 70)
    print("PREPROCESSING 1: OBSERVATION ENCODING (raw game state -> 1213-dim)")
    print("=" * 70)

    # Sample a fresh game state (a Player at a given turn).
    player = sample_player(turn=5, seed=42)

    obs = encode_state(player)
    print(f"\nObservation vector shape : {obs.shape}")
    print(f"Data type                : {obs.dtype}")
    print(f"Value range              : [{obs.min()}, {obs.max()}]")

    # Breakdown of the vector by block.
    n_pets = len(SuperAutoPetsParallelEnv.ALL_PETS)
    n_statuses = len(SuperAutoPetsParallelEnv.ALL_STATUSES)
    n_foods = len(SuperAutoPetsParallelEnv.ALL_FOODS)
    # team: 5 pets * (n_pets + 2 + n_statuses)
    team_block = 5 * (n_pets + 2 + n_statuses)
    # shop pets: 6 * (n_pets + 2 + n_statuses)
    shop_pet_block = 6 * (n_pets + 2 + n_statuses)
    # shop foods: 2 * (n_foods + 1)
    shop_food_block = 2 * (n_foods + 1)
    scalar_block = 5

    print(f"\nBlock breakdown (sums to {team_block + shop_pet_block + shop_food_block + scalar_block}):")
    print(f"  Team pets (5 slots)     : {team_block}")
    print(f"  Shop pets (6 slots)     : {shop_pet_block}")
    print(f"  Shop foods (2 slots)    : {shop_food_block}")
    print(f"  Scalar context (5)      : {scalar_block}")

    # Show a few non-zero entries to illustrate the one-hot encoding.
    nz = np.nonzero(obs)[0]
    print(f"\nNon-zero entries          : {len(nz)} of {obs.shape[0]}")
    print("  (one-hot identities + normalized stats are the non-zero values)")

    return obs


# ---------------------------------------------------------------------------
# 2. Action masking
# ---------------------------------------------------------------------------
def demonstrate_action_masking():
    """Show the valid-action mask and the available actions for a state."""
    print("\n" + "=" * 70)
    print("PREPROCESSING 2: ACTION MASKING (213-dim bool valid-action mask)")
    print("=" * 70)

    player = sample_player(turn=5, seed=42)

    mask = action_mask(player)
    print(f"\nAction mask shape : {mask.shape}")
    print(f"Valid actions     : {int(mask.sum())} of {mask.shape[0]}")

    available = avail_actions(player)
    print(f"\nAvailable actions ({len(available)}):")
    for action_int in sorted(available.keys()):
        print(f"  {action_int:>3} -> {action_to_label(player, action_int)}")

    # Verify the mask is consistent with the available actions.
    mask_ints = set(np.nonzero(mask)[0].tolist())
    avail_ints = set(available.keys())
    assert mask_ints == avail_ints, "Mask and available actions disagree!"
    print("\n[OK] action mask is consistent with the available actions.")


# ---------------------------------------------------------------------------
# 3. Justification summary
# ---------------------------------------------------------------------------
def justification():
    print("\n" + "=" * 70)
    print("JUSTIFICATION: WHY NO EXTERNAL DATA IMPORT / IMPUTATION / BINNING")
    print("=" * 70)
    print("""
- Data source: the game environment itself (no static dataset to import).
- Imputation: not needed — the observation encoder pads missing pets/foods
  with explicit 'pet-none'/'food-none' placeholders (zeros), so there are no
  missing values to impute.
- Binning: not needed — continuous features (attack, health, gold, turn) are
  normalized to [0, 1] rather than binned, preserving full resolution.
- Filtering / outlier treatment: not needed — the environment only generates
  valid in-game states; there are no measurement outliers.
- Feature engineering: the core preprocessing — one-hot pet/food/status
  encoding, normalization, fixed-length padding, and action masking.
- Text processing: not applicable (no free-text features).
""")


if __name__ == "__main__":
    demonstrate_observation_encoding()
    demonstrate_action_masking()
    justification()
    print("\nDone. See 02_data_splitting_and_sampling.py for the splitting step.")
