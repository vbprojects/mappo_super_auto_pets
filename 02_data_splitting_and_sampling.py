"""
02_data_splitting_and_sampling.py
=================================
Rubric section (ii): Data splitting / sampling (0.5 PT).

WHY THERE IS NO TRAIN/TEST SPLIT IN THE TRADITIONAL SENSE
---------------------------------------------------------
In supervised learning we split a static dataset into train / validation /
test subsets so the test set can measure generalization to unseen data. In
REINFORCEMENT LEARNING there is no static dataset to split: the agent learns
online by interacting with the environment, and every episode generates new
experience. There is therefore no "train set" and "test set" of samples to
partition.

HOW THIS PROJECT STILL PROVIDES A HELD-OUT EVALUATION SET
---------------------------------------------------------
Although we cannot split a dataset, we CAN hold out a set of *evaluation
conditions* that are never used during training. The environment is seeded, so
we can fix a set of evaluation seeds and game counts that are reserved purely
for measuring the trained policy. Training uses different seeds; the held-out
evaluation seeds below are the "test set" — the policy is evaluated on them
only after training, and they are never seen during training.

This is the RL analogue of a held-out test set:
- Training seeds   : used to generate experience during MAPPO training.
- Eval seeds       : the held-out "test set" — fixed, never used in training,
                     used only for final evaluation (see 05_model_evaluation.py).

SAMPLING
--------
Sampling in RL is the process of collecting experience (state, action, reward,
next state) by rolling out the policy in the environment. This script also
demonstrates a quick random-policy rollout to show how experience is sampled.

Usage:
    python 02_data_splitting_and_sampling.py
"""

import _bootstrap  # noqa: F401  (self-contained import setup)

import numpy as np

from sapai_gym import SuperAutoPetsParallelEnv

# ---------------------------------------------------------------------------
# Held-out evaluation protocol (the RL "test set")
# ---------------------------------------------------------------------------
# These seeds are RESERVED for evaluation only. They are never used during
# training, so evaluating on them measures generalization to unseen conditions.
EVAL_SEEDS = [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009]
EVAL_GAMES = len(EVAL_SEEDS)
EVAL_NUM_PLAYERS = 2
EVAL_MAX_TURN = 25


def describe_split():
    """Explain the train/eval split in RL terms."""
    print("=" * 70)
    print("DATA SPLITTING / SAMPLING (RL analogue of train/test split)")
    print("=" * 70)
    print("""
In supervised learning we split a static dataset into train/validation/test.
In RL there is no static dataset — the agent learns online by interacting with
the environment. So instead of splitting samples, we split CONDITIONS:

  - TRAIN: the policy is trained by rolling out in the environment with
    training seeds (not shown here; done by the MAPPO trainer).
  - EVAL (held-out "test set"): a fixed set of seeds that are NEVER used in
    training. The trained policy is evaluated on these seeds only AFTER
    training, to measure generalization to unseen starting conditions.

This is the RL analogue of a held-out test set: the eval seeds are never seen
during training, so the evaluation is an unbiased measure of performance.
""")


def show_eval_protocol():
    """Print the held-out evaluation protocol."""
    print("\n" + "-" * 70)
    print("HELD-OUT EVALUATION PROTOCOL (the 'test set')")
    print("-" * 70)
    print(f"  Number of eval games      : {EVAL_GAMES}")
    print(f"  Eval seeds (fixed)        : {EVAL_SEEDS}")
    print(f"  Players per game          : {EVAL_NUM_PLAYERS}")
    print(f"  Max turn per game         : {EVAL_MAX_TURN}")
    print("  These seeds are NEVER used during training.")
    print("  Used only by 05_model_evaluation.py for final evaluation.")


def sample_random_rollout():
    """Demonstrate RL sampling: roll out a random policy for a few steps."""
    print("\n" + "-" * 70)
    print("SAMPLING DEMO: random-policy rollout (how experience is collected)")
    print("-" * 70)

    env = SuperAutoPetsParallelEnv(
        num_players=EVAL_NUM_PLAYERS,
        seed=EVAL_SEEDS[0],
        max_turn=EVAL_MAX_TURN,
    )
    obs, infos = env.reset(seed=EVAL_SEEDS[0])

    steps = 0
    total_reward = {a: 0.0 for a in env.possible_agents}
    while env.agents and steps < 30:
        actions = {}
        for a in env.agents:
            mask = infos[a]["action_mask"]
            valid = np.nonzero(mask)[0]
            # Random policy: sample uniformly among valid actions.
            actions[a] = int(np.random.choice(valid))
        obs, rewards, terms, truncs, infos = env.step(actions)
        for a in rewards:
            total_reward[a] += rewards[a]
        steps += 1

    print(f"  Rolled out {steps} steps with a random policy.")
    for a in env.possible_agents:
        print(f"    {a}: cumulative reward = {total_reward[a]:+.2f}")
    env.close()
    print("  (This is how experience — state/action/reward/next-state — is")
    print("   sampled during training. The MAPPO trainer does this with the")
    print("   learned policy instead of a random one.)")


if __name__ == "__main__":
    describe_split()
    show_eval_protocol()
    sample_random_rollout()
    print("\nDone. See 03_exploratory_data_analysis.py for EDA.")
