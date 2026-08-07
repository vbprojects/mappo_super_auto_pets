"""
05_model_evaluation.py
======================
Rubric section (v): Model evaluation (1 PT).

This script evaluates the trained MAPPO policy on the HELD-OUT evaluation
seeds defined in 02_data_splitting_and_sampling.py (the RL "test set" — seeds
never used during training). It computes and reports:

  - Win rate        : fraction of agents that reach 10 wins (the game win).
  - Average placement: mean finishing placement (1 = winner, N = first out).
  - Average reward  : mean episode return (and std).
  - Action distribution: how often each action category is chosen (reveals
    whether the policy collapsed to a single action, e.g. roll-spam).

It also runs a HEAD-TO-HEAD comparison against an earlier checkpoint to show
that the trained policy is stronger than an earlier training snapshot.

The metrics demonstrate the system is working: a well-trained policy should
win more often, place higher (lower placement number), and use a diverse set
of actions rather than collapsing to one.

Usage:
    python 05_model_evaluation.py \
        --checkpoint data/mappo_6522880.pt \
        --opponent data/mappo_1605632.pt \
        --games 20
"""

import _bootstrap  # noqa: F401  (self-contained import setup)

import argparse
import json
import os
from collections import Counter

import numpy as np
import torch
from tqdm import tqdm

from model import MaskedActorCritic
from sapai_model import load_model
from sapai_gym import SuperAutoPetsParallelEnv
from sapai_gym.SuperAutoPetsParallelEnv import get_action_name

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

OBS_DIM = 1213
ACT_DIM = 213

# Held-out evaluation seeds (the RL "test set") — see 02_data_splitting_and_sampling.py.
EVAL_SEEDS = [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009]


# ---------------------------------------------------------------------------
# Greedy action selection
# ---------------------------------------------------------------------------
def greedy_action(actor, obs, mask):
    """Select the action with the highest masked logit (greedy/argmax)."""
    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    mask_t = torch.tensor(mask, dtype=torch.bool).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        features = actor.shared(obs_t)
        logits = actor.actor_head(actor.actor_tower(features))
        logits = logits.masked_fill(~mask_t, -1e9)
        action = int(logits.argmax(dim=-1).item())
    return action


# ---------------------------------------------------------------------------
# Evaluation on held-out seeds
# ---------------------------------------------------------------------------
def evaluate(actor, num_players: int = 2, num_games: int = 10, max_turn: int = 25):
    """Evaluate the actor on the held-out eval seeds with greedy actions.

    Returns a dict of metrics: win_rate, avg_place, avg_reward, reward_std,
    and the action distribution.
    """
    actor.eval()
    rewards_all, placements_all, wins_all = [], [], []
    action_counts = Counter()

    for game in range(num_games):
        seed = EVAL_SEEDS[game % len(EVAL_SEEDS)]
        env = SuperAutoPetsParallelEnv(num_players=num_players, seed=seed, max_turn=max_turn)
        obs, infos = env.reset(seed=seed)
        ep_rewards = {a: 0.0 for a in env.possible_agents}

        while env.agents:
            actions = {}
            for a in env.agents:
                if env.ended.get(a, False):
                    actions[a] = 0  # end_turn (no-op when frozen)
                    continue
                action = greedy_action(actor, obs[a], infos[a]["action_mask"])
                actions[a] = action
                action_counts[get_action_name(action)] += 1
            obs, rewards, terms, truncs, infos = env.step(actions)
            for a in rewards:
                ep_rewards[a] += rewards[a]
            if not env.agents:
                break

        for a in env.possible_agents:
            rewards_all.append(ep_rewards[a])
            p = infos.get(a, {}).get("placement")
            if p is not None:
                placements_all.append(p)
            w = infos.get(a, {}).get("wins", 0)
            wins_all.append(1.0 if w >= 10 else 0.0)
        env.close()

    metrics = {
        "num_games": num_games,
        "num_players": num_players,
        "win_rate": float(np.mean(wins_all)) if wins_all else 0.0,
        "avg_place": float(np.mean(placements_all)) if placements_all else 0.0,
        "avg_reward": float(np.mean(rewards_all)) if rewards_all else 0.0,
        "reward_std": float(np.std(rewards_all)) if rewards_all else 0.0,
        "action_distribution": dict(action_counts),
    }
    actor.train()
    return metrics


def print_metrics(metrics):
    """Pretty-print the evaluation metrics."""
    print("\n" + "=" * 70)
    print("MODEL EVALUATION (held-out eval seeds)")
    print("=" * 70)
    print(f"  Games played        : {metrics['num_games']}")
    print(f"  Players per game    : {metrics['num_players']}")
    print(f"  Win rate            : {metrics['win_rate'] * 100:.1f}%")
    print(f"  Average placement   : {metrics['avg_place']:.2f}  (1 = winner)")
    print(f"  Average reward      : {metrics['avg_reward']:+.2f}  (std {metrics['reward_std']:.2f})")
    print("\n  Action distribution:")
    total = sum(metrics["action_distribution"].values())
    for name, count in sorted(metrics["action_distribution"].items(), key=lambda x: -x[1]):
        print(f"    {name:<14}: {count:>5}  ({count / max(total, 1) * 100:5.1f}%)")


# ---------------------------------------------------------------------------
# Head-to-head comparison vs an earlier checkpoint
# ---------------------------------------------------------------------------
def head_to_head(model_a, model_b, num_games: int = 20, max_turn: int = 25):
    """Play 2-player games: player_0 = model_a, player_1 = model_b.

    Returns (wins_a, wins_b, draws) over the games.
    """
    model_a.eval()
    model_b.eval()
    wins_a = wins_b = draws = 0

    for game in range(num_games):
        seed = EVAL_SEEDS[game % len(EVAL_SEEDS)]
        env = SuperAutoPetsParallelEnv(num_players=2, seed=seed, max_turn=max_turn)
        obs, infos = env.reset(seed=seed)
        # Force round 1 and 10 lives so neither model gives up prematurely.
        for a in env.possible_agents:
            env.players[a].turn = 1
            env.players[a].lives = 10
            env.players[a].shop.turn = 1
            env.players[a].shop.update_shop_rules()

        policies = {"player_0": model_a, "player_1": model_b}
        while env.agents:
            actions = {}
            for a in env.agents:
                if env.ended.get(a, False):
                    actions[a] = 0
                    continue
                actions[a] = greedy_action(policies[a], obs[a], infos[a]["action_mask"])
            obs, rewards, terms, truncs, infos = env.step(actions)
            if not env.agents:
                break

        p0 = infos.get("player_0", {}).get("placement")
        p1 = infos.get("player_1", {}).get("placement")
        if p0 is not None and p1 is not None:
            if p0 < p1:
                wins_a += 1
            elif p1 < p0:
                wins_b += 1
            else:
                draws += 1
        env.close()

    model_a.train()
    model_b.train()
    return {"wins_a": wins_a, "wins_b": wins_b, "draws": draws}


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained MAPPO policy")
    parser.add_argument("--checkpoint", type=str, default="data/mappo_6522880.pt",
                        help="Path to the primary MAPPO checkpoint")
    parser.add_argument("--opponent", type=str, default="data/mappo_1605632.pt",
                        help="Earlier checkpoint for head-to-head comparison")
    parser.add_argument("--games", type=int, default=10,
                        help="Number of eval games (uses held-out seeds)")
    parser.add_argument("--num-players", type=int, default=2)
    parser.add_argument("--max-turn", type=int, default=25)
    args = parser.parse_args()

    # Load the primary policy.
    print(f"Loading primary checkpoint: {args.checkpoint}")
    actor = load_model(args.checkpoint, OBS_DIM, ACT_DIM).to(DEVICE)

    # 1. Held-out evaluation.
    metrics = evaluate(actor, args.num_players, args.games, args.max_turn)
    print_metrics(metrics)

    # 2. Head-to-head vs an earlier checkpoint.
    print("\n" + "=" * 70)
    print("HEAD-TO-HEAD: primary vs earlier checkpoint")
    print("=" * 70)
    print(f"  Opponent checkpoint: {args.opponent}")
    opponent = load_model(args.opponent, OBS_DIM, ACT_DIM).to(DEVICE)
    h2h = head_to_head(actor, opponent, args.games, args.max_turn)
    print(f"  Primary wins : {h2h['wins_a']}")
    print(f"  Opponent wins: {h2h['wins_b']}")
    print(f"  Draws        : {h2h['draws']}")
    primary_win_rate = h2h["wins_a"] / max(h2h["wins_a"] + h2h["wins_b"], 1)
    print(f"  Primary win rate (excl. draws): {primary_win_rate * 100:.1f}%")

    # 3. Save results.
    results = {"held_out_eval": metrics, "head_to_head": h2h,
               "primary_checkpoint": args.checkpoint,
               "opponent_checkpoint": args.opponent}
    out = os.path.join(RESULTS_DIR, "evaluation_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
