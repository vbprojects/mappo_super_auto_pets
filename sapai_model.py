"""
Adapter to reconstruct model observations/actions from a sampled `sapai.Player`.

Bridges the standalone dashboard state-sampler and the `MaskedActorCritic`
model trained by `sapai_expr.py`. It uses the same encoding/action-masking
helpers as the PettingZoo env so dashboard and training share identical
observation/action semantics.
"""

from typing import List, Tuple, Dict

import numpy as np
import torch
from torch.distributions import Categorical

from model import MaskedActorCritic
from sapai import Player
from sapai_gym.SuperAutoPetsParallelEnv import (
    SuperAutoPetsParallelEnv,
    get_action_name,
)


# A throwaway env instance exposes the protected per-player helpers that only
# read from a `sapai.Player` (no full arena needed).
_ENV = SuperAutoPetsParallelEnv.__new__(SuperAutoPetsParallelEnv)
_AGENT = "_single"


def _prep_env():
    """Ensure the shim env has the attributes the helpers expect."""
    if not hasattr(_ENV, "last_action"):
        _ENV.last_action = {_AGENT: None}
    if not hasattr(_ENV, "ended"):
        _ENV.ended = {_AGENT: False}


def encode_state(player: Player) -> np.ndarray:
    """Encode a Player into the model observation vector."""
    _prep_env()
    return _ENV._encode_state(player)


def action_mask(player: Player) -> np.ndarray:
    """Return the bool action mask (True = valid) for the current state."""
    _prep_env()
    return np.array(_ENV._action_mask(player, _AGENT), dtype=bool)


def avail_actions(player: Player) -> Dict[int, tuple]:
    """Return {action_int: (bound_method, *args)} for the current state."""
    _prep_env()
    return _ENV._avail_actions(player, _AGENT)


def action_to_label(player: Player, action: int) -> str:
    """Convert an action int to a human-readable label like 'buy_pet(shop_idx=2)'."""
    available = avail_actions(player)
    if action not in available:
        return f"<invalid: {action}> ({get_action_name(action)})"
    method, *args = available[action]
    method_name = method.__name__
    if args:
        arg_str = ", ".join(str(a) for a in args)
        return f"{method_name}({arg_str})"
    return f"{method_name}"


def model_forward(
    model, obs: np.ndarray, mask: np.ndarray, temperature: float = 1.0
) -> dict:
    """Run the model on an observation + mask.

    Returns a dict with: action, log_prob, entropy, value, and top-k probs.
    """
    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    mask_t = torch.tensor(mask, dtype=torch.bool).unsqueeze(0)

    with torch.no_grad():
        features = model.shared(obs_t)
        logits = model.actor_head(features)
        # Apply mask + temperature
        logits = logits / temperature
        logits = logits.masked_fill(~mask_t, -1e9)
        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        value = model.critic_head(features).squeeze(-1)

        # Top-k valid action probabilities
        probs = dist.probs.squeeze(0)  # (act_dim,)
        valid = mask.nonzero()[0]  # indices of valid actions
        valid_probs = [(int(i), float(probs[i])) for i in valid]
        valid_probs.sort(key=lambda x: x[1], reverse=True)

    return {
        "action": int(action.item()),
        "log_prob": float(log_prob.item()),
        "entropy": float(entropy.item()),
        "value": float(value.item()),
        "top_k": valid_probs[:10],
    }


def load_model(path: str, obs_dim: int, act_dim: int, hidden: int = 1024):
    """Load a MaskedActorCritic from a checkpoint file.

    Supports three formats:
      - Bare PPO state_dict (e.g. `masked_ppo_final.pt`).
      - `{"state_dict": ...}` container.
      - MAPPO container `{"actor": ..., "critic": ..., "obs_dim": ...,
        "act_dim": ..., "hidden": ...}` (extracts the actor; uses the
        checkpoint's metadata for obs_dim/act_dim/hidden when present).

    `hidden` must match the architecture used during training (default 1024).
    """
    state = torch.load(path, map_location="cpu")

    # MAPPO container: extract actor + metadata
    if isinstance(state, dict) and "actor" in state:
        actor_state = state["actor"]
        if "obs_dim" in state:
            obs_dim = int(state["obs_dim"])
        if "act_dim" in state:
            act_dim = int(state["act_dim"])
        if "hidden" in state:
            hidden = int(state["hidden"])
        model = MaskedActorCritic(obs_dim, act_dim, hidden, **arch_kwargs(state))
        model.load_state_dict(actor_state)
        model.eval()
        return model

    # PPO: bare state_dict or {"state_dict": ...}
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model = MaskedActorCritic(obs_dim, act_dim, hidden, **arch_kwargs(state))
    model.load_state_dict(state)
    model.eval()
    return model


def arch_kwargs(state: dict) -> dict:
    """Extract optional architecture kwargs from a checkpoint dict.

    Returns only the keys that are present, so older checkpoints (which lack
    these fields) fall back to the defaults in `MaskedActorCritic`.
    """
    kwargs = {}
    for key in ("depth", "use_norm", "dropout", "residual", "separate_towers"):
        if key in state:
            kwargs[key] = state[key]
    return kwargs
