"""
04_mappo_modeling_and_training.py
=================================
Rubric section (iv): RL algorithms and relevant modeling (1.5 PT).

This script documents and demonstrates the MAPPO (Multi-Agent Proximal Policy
Optimization) modeling approach used for the Super Auto Pets arena.

WHY MAPPO (AND NOT PPO)
-----------------------
Super Auto Pets is a MULTI-AGENT game: N players compete simultaneously in the
same arena. A single-agent PPO policy would treat the other agents as part of
the (stationary) environment, which is a poor fit because the other agents are
themselves learning and adapting. MAPPO extends PPO to the multi-agent setting
with a CENTRALIZED CRITIC: the value function conditions on the concatenated
observations of ALL live agents, giving better credit assignment while the
actor (policy) remains decentralized and only sees its own observation.

THE MAPPO ALGORITHM
-------------------
1. Shared, action-masked actor (MaskedActorCritic): a residual MLP trunk with
   separate actor and critic towers. The actor outputs logits over the 213
   actions; invalid actions are masked out so the policy can never pick an
   illegal move.
2. Centralized critic: a separate MLP over the joint observation (concatenated
   observations of all live agents, padded to a fixed num_players) -> scalar
   value estimate.
3. On-policy rollout: agents act in the environment, collecting
   (obs, action, log_prob, mask, reward, done) plus the joint observation.
4. GAE (Generalized Advantage Estimation): computes advantages/returns per env
   (each env is an independent trajectory).
5. PPO update: clipped surrogate actor loss, centralized-critic MSE, entropy
   bonus, advantage normalization.

This script:
  - Loads the pretrained MAPPO checkpoint (the actor).
  - Prints an architecture summary (layer sizes, parameter counts).
  - Optionally fine-tunes the actor briefly (--fine-tune-steps) to demonstrate
    the training loop.
  - Saves a model summary to results/.

Usage:
    python 04_mappo_modeling_and_training.py \
        --checkpoint data/mappo_6522880.pt \
        [--fine-tune-steps 200]
"""

import _bootstrap  # noqa: F401  (self-contained import setup)

import argparse
import json
import os

import numpy as np
import torch

from model import MaskedActorCritic
from sapai_model import load_model
from sapai_gym import SuperAutoPetsParallelEnv

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

OBS_DIM = 1213
ACT_DIM = 213


# ---------------------------------------------------------------------------
# Architecture summary
# ---------------------------------------------------------------------------
def summarize_architecture(model: MaskedActorCritic) -> dict:
    """Print and return a summary of the actor-critic architecture."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    summary = {
        "obs_dim": model.obs_dim,
        "act_dim": model.act_dim,
        "hidden": model.hidden,
        "depth": model.depth,
        "use_norm": model.use_norm,
        "dropout": model.dropout,
        "residual": model.residual,
        "separate_towers": model.separate_towers,
        "total_params": total,
        "trainable_params": trainable,
    }

    print("=" * 70)
    print("MAPPO ACTOR-CRITIC ARCHITECTURE")
    print("=" * 70)
    print(f"  Observation dim      : {model.obs_dim}")
    print(f"  Action dim           : {model.act_dim}")
    print(f"  Hidden width         : {model.hidden}")
    print(f"  Shared trunk depth   : {model.depth}")
    print(f"  LayerNorm            : {model.use_norm}")
    print(f"  Dropout              : {model.dropout}")
    print(f"  Residual connections : {model.residual}")
    print(f"  Separate towers      : {model.separate_towers}")
    print(f"  Total parameters     : {total:,}")
    print(f"  Trainable parameters : {trainable:,}")
    print(f"  Device               : {DEVICE}")
    return summary


# ---------------------------------------------------------------------------
# MAPPO algorithm description
# ---------------------------------------------------------------------------
def describe_mappo():
    """Print a concise description of the MAPPO algorithm."""
    print("\n" + "=" * 70)
    print("THE MAPPO ALGORITHM (Multi-Agent PPO with centralized critic)")
    print("=" * 70)
    print("""
MAPPO = PPO + a centralized critic for the multi-agent setting.

Actor (decentralized policy):
  pi_theta(a | o_i)  -- each agent i picks an action from its own observation
  o_i. The actor is a MaskedActorCritic whose logits are masked so invalid
  actions have probability ~0.

Centralized critic (value function):
  V_phi(o_1, ..., o_N)  -- conditions on the JOINT observation of all live
  agents (concatenated, padded to a fixed num_players). This gives better
  credit assignment: the value function can reason about the whole arena.

Training objective (per PPO update):
  L = L_actor + c1 * L_critic - c2 * H(pi)

  L_actor   = E[ min( r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t ) ]
              where r_t = pi_theta(a|o) / pi_old(a|o) is the importance ratio
              and A_t is the GAE advantage.
  L_critic  = MSE( V_phi(joint_obs), returns )
  H(pi)     = policy entropy bonus (encourages exploration).

Advantages are computed with Generalized Advantage Estimation (GAE):
  A_t = sum_{l>=0} (gamma*lam)^l * delta_{t+l}
  delta_t = r_t + gamma * V(s_{t+1}) * (1 - done) - V(s_t)

This is exactly the algorithm implemented in the parent workspace's
mappo_train.py (CentralizedCritic + MAPPOBuffer + GAE), which produced the
checkpoint we load here.
""")


# ---------------------------------------------------------------------------
# Optional short fine-tuning demo
# ---------------------------------------------------------------------------
def fine_tune(actor, steps: int, num_players: int = 2, seed: int = 0):
    """Run a short MAPPO-style fine-tune of the actor.

    This is a lightweight demonstration of the training loop (not a full
    MAPPO run — the full trainer lives in the parent workspace). It updates
    the actor with a simple policy-gradient step on a few rollouts so the
    script shows the modeling/training machinery in action.

    Returns the mean reward over the fine-tune steps.
    """
    print("\n" + "-" * 70)
    print(f"FINE-TUNE DEMO: {steps} steps of policy-gradient updates")
    print("-" * 70)

    actor.train()
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-4)
    env = SuperAutoPetsParallelEnv(num_players=num_players, seed=seed, max_turn=25)
    obs, infos = env.reset(seed=seed)

    ep_rewards = {a: 0.0 for a in env.possible_agents}
    log_probs = []
    rewards = []
    step = 0
    while step < steps and env.agents:
        actions = {}
        for a in env.agents:
            if env.ended.get(a, False):
                actions[a] = 0
                continue
            obs_t = torch.tensor(obs[a], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            mask_t = torch.tensor(infos[a]["action_mask"], dtype=torch.bool).unsqueeze(0).to(DEVICE)
            # NOTE: no torch.no_grad() here — we need the log_prob to carry a
            # gradient for the policy-gradient update below.
            action, log_prob, _, _ = actor.get_action_and_value(obs_t, mask_t)
            actions[a] = int(action.item())
            log_probs.append(log_prob)
        obs, rewards_step, terms, truncs, infos = env.step(actions)
        for a in rewards_step:
            ep_rewards[a] += rewards_step[a]
            rewards.append(torch.tensor(rewards_step[a], device=DEVICE))
        step += 1

        # A simple policy-gradient update every few steps.
        if step % 8 == 0 and log_probs:
            log_probs_t = torch.stack(log_probs)
            rewards_t = torch.stack(rewards)
            # Normalize rewards as a crude advantage proxy.
            adv = (rewards_t - rewards_t.mean()) / (rewards_t.std() + 1e-8)
            loss = -(log_probs_t * adv.detach()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            log_probs = []
            rewards = []

    env.close()
    actor.eval()
    mean_reward = float(np.mean(list(ep_rewards.values())))
    print(f"  Fine-tune mean episode reward: {mean_reward:+.2f}")
    return mean_reward


def main():
    parser = argparse.ArgumentParser(description="MAPPO modeling and training demo")
    parser.add_argument("--checkpoint", type=str,
                        default="data/mappo_6522880.pt",
                        help="Path to the MAPPO checkpoint (.pt)")
    parser.add_argument("--fine-tune-steps", type=int, default=0,
                        help="Optional short fine-tune (0 = skip)")
    parser.add_argument("--num-players", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Load the pretrained MAPPO actor.
    print(f"Loading MAPPO checkpoint: {args.checkpoint}")
    actor = load_model(args.checkpoint, OBS_DIM, ACT_DIM)
    actor = actor.to(DEVICE)
    actor.eval()

    summary = summarize_architecture(actor)
    describe_mappo()

    if args.fine_tune_steps > 0:
        summary["fine_tune_mean_reward"] = fine_tune(
            actor, args.fine_tune_steps, args.num_players, args.seed
        )

    # Save the model summary.
    out = os.path.join(RESULTS_DIR, "model_summary.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
