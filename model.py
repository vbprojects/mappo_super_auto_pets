"""
MaskedActorCritic model definition.

Single source of truth for the policy network used in both training
(`sapai_expr.py`, `mappo_train.py`) and inference (`sapai_model.py` /
dashboard). Keeping the model in its own module prevents architecture drift
between training and checkpoint loading.

Architecture (more expressive than a plain MLP stack):
  - A shared trunk of residual MLP blocks with optional LayerNorm + dropout.
  - Separate actor and critic towers on top of the shared trunk, so the policy
    and value function can specialize while still sharing low-level features.
  - Optional residual connections between blocks for better gradient flow in
    deep networks.

The public interface (`get_value`, `get_action_and_value`) and the attributes
`obs_dim`, `act_dim`, `hidden` are preserved so existing training / inference /
Optuna code keeps working unchanged.
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical


class MLPBlock(nn.Module):
    """A single residual MLP block: Linear -> (LayerNorm) -> ReLU -> Dropout.

    When `residual` is True and the input/output dims match, the block adds a
    skip connection (x + f(x)) which helps gradient flow in deep networks.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        use_norm: bool = True,
        dropout: float = 0.0,
        residual: bool = False,
    ):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim) if use_norm else nn.Identity()
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.residual = residual and (in_dim == out_dim)
        # Projection for residual when dims differ (rare, but safe).
        self.shortcut = (
            nn.Linear(in_dim, out_dim) if residual and in_dim != out_dim else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout(self.act(self.norm(self.linear(x))))
        if self.residual:
            out = out + x
        elif self.shortcut is not None:
            out = out + self.shortcut(x)
        return out


class MaskedActorCritic(nn.Module):
    """Actor-critic with masked action logits and a separate value head.

    Args:
        obs_dim: size of the observation vector.
        act_dim: number of discrete actions.
        hidden: width of the hidden layers.
        depth: number of hidden blocks in the shared trunk.
        use_norm: apply LayerNorm in each block.
        dropout: dropout probability in each block (0 = disabled).
        residual: add residual (skip) connections between blocks.
        separate_towers: use separate MLP towers for actor and critic on top of
            the shared trunk (more expressive than a single shared head).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 1024,
        depth: int = 6,
        use_norm: bool = True,
        dropout: float = 0.0,
        residual: bool = True,
        separate_towers: bool = True,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.depth = depth
        self.use_norm = use_norm
        self.dropout = dropout
        self.residual = residual
        self.separate_towers = separate_towers

        # Shared trunk: obs -> hidden (kept under the name `shared` so that
        # checkpoints saved with the older architecture that used `shared`
        # remain loadable when depth matches).
        layers = [nn.Linear(obs_dim, hidden), nn.ReLU()]
        for _ in range(depth - 1):
            layers.append(
                MLPBlock(
                    hidden,
                    hidden,
                    use_norm=use_norm,
                    dropout=dropout,
                    residual=residual,
                )
            )
        self.shared = nn.Sequential(*layers)

        if separate_towers:
            # Separate towers let the policy and value function specialize.
            self.actor_tower = nn.Sequential(
                MLPBlock(hidden, hidden, use_norm=use_norm, dropout=dropout, residual=residual),
                MLPBlock(hidden, hidden, use_norm=use_norm, dropout=dropout, residual=residual),
            )
            self.critic_tower = nn.Sequential(
                MLPBlock(hidden, hidden, use_norm=use_norm, dropout=dropout, residual=residual),
                MLPBlock(hidden, hidden, use_norm=use_norm, dropout=dropout, residual=residual),
            )
            self.actor_head = nn.Linear(hidden, act_dim)
            self.critic_head = nn.Linear(hidden, 1)
        else:
            self.actor_tower = nn.Identity()
            self.critic_tower = nn.Identity()
            self.actor_head = nn.Linear(hidden, act_dim)
            self.critic_head = nn.Linear(hidden, 1)

    def _features(self, obs: torch.Tensor) -> torch.Tensor:
        return self.shared(obs)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass returning the actor logits (for visualization/tracing).

        This is a convenience method so tools like visualtorch (which require a
        `forward`) can trace the network. Training/inference use
        `get_action_and_value` / `get_value`; this just exposes the actor path.
        """
        features = self._features(obs)
        return self.actor_head(self.actor_tower(features))

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        features = self._features(obs)
        return self.critic_head(self.critic_tower(features)).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor = None,
        action: torch.Tensor = None,
    ):
        features = self._features(obs)
        logits = self.actor_head(self.actor_tower(features))
        # Guard against NaN/Inf logits (can occur from training instability).
        # Replace invalid values with 0 so Categorical doesn't crash; the
        # upstream clipping should prevent this, but this is a safety net.
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
        if action_mask is not None:
            # Use a large negative number instead of -inf to avoid numerical
            # issues in log_softmax / log_prob computations (which can produce
            # NaN or incorrect values with -inf logits).
            logits = logits.masked_fill(~action_mask.bool(), -1e9)
        dist = Categorical(logits=logits)
        value = self.critic_head(self.critic_tower(features)).squeeze(-1)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value
