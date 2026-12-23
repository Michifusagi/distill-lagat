"""On-policy GRPO for the feed-forward GNN with sampled CS-PIBT preferences."""

from dataclasses import dataclass

import numpy as np
import torch
from pogema import pogema_v0
from torch.distributions import Categorical, kl_divergence
from torch_geometric.data import Data

from .cs_pibt import CSPIBT
from .features import get_cost_to_go_matrices, get_pyg_data_from_observations


@dataclass
class Rollout:
    # Each graph also stores node-wise legal masks, padded prefixes and old log probs.
    steps: list[Data]
    solved: bool
    makespan: int
    max_steps: int
    goal_fraction: float
    sum_of_costs: int
    sum_of_costs_lb: float
    makespan_lb: float
    reward: float = 0.0
    advantage: float = 0.0


def get_legal_action_mask(grid, positions, moves):
    """Static legality only. Conflicts are examined by PIBT and count in the prefix."""
    targets = np.asarray(positions)[:, None, :] + np.asarray(moves)
    x, y = targets[..., 0], targets[..., 1]
    legal = (x >= 0) & (x < grid.shape[0]) & (y >= 0) & (y < grid.shape[1])
    legal[legal] = grid[x[legal], y[legal]] == 0
    return torch.from_numpy(legal)

# 各エージェントの行動の対数尤度
def compute_pl_log_prob(logits, prefixes, legal_mask):
    """Log likelihood per agent of the examined ranking, right-padded with -1."""
    # prefixesは各エージェントの行動の優先順位、検討されなかったものは-1
    remaining = legal_mask
    result = logits.new_zeros(logits.size(0))
    for action in prefixes.unbind(dim=1):
        active = action >= 0
        index = action.clamp_min(0).unsqueeze(1)
        # A completed row may have exhausted all legal moves. Avoid logsumexp(-inf).
        scores = logits.masked_fill(~remaining, -torch.inf)
        scores = torch.where(active[:, None], scores, 0.0)
        chosen = scores.gather(1, index).squeeze(1)
        result = result + torch.where(active, chosen - scores.logsumexp(1), 0.0)
        remaining = remaining.scatter(1, index, False)
    return result

# group : 同じインスタンスの複数のロールアウト
def compute_advantages(group: list[Rollout]) -> float:
    """Set one advantage per trajectory and return the group's reward std."""
    rewards = np.asarray([r.reward for r in group], dtype=float)
    if not np.isfinite(rewards).all():
        raise ValueError("Non-finite rollout reward")
    std = float(rewards.std())
    for rollout, value in zip(group, (rewards - rewards.mean()) / max(std, 1e-8)):
        rollout.advantage = float(value)
    return std

# １回分のrollout
@torch.no_grad()
def collect_rollout(model, grid_config, device="cpu") -> Rollout:
    """Reset the same seeded instance for each sample, without resetting torch RNG."""
    model.eval()
    env = pogema_v0(grid_config=grid_config)
    try:
        obs, _ = env.reset()
        grid = obs[0]["global_obstacles"]
        moves = grid_config.MOVES
        pibt = CSPIBT(grid, moves)
        distances = get_cost_to_go_matrices(obs)
        lower = np.array([d[o["global_xy"]] for d, o in zip(distances, obs)])
        if not np.isfinite(lower).all():
            raise ValueError("Unreachable goal in training instance")
        priorities = lower / grid.size
        max_steps = grid_config.max_episode_steps
        arrival = np.zeros(len(obs), dtype=int)
        steps = []
        for t in range(max_steps):
            positions = [o["global_xy"] for o in obs]
            data = get_pyg_data_from_observations(
                obs, model.obs_radius, cost_to_go_matrices=distances
            ).to(device)
            logits = model(data)
            legal = get_legal_action_mask(grid, positions, moves).to(device)
            # Gumbel sorting samples without replacement even for tiny probabilities.
            scores = logits - torch.empty_like(logits).exponential_().log()
            order = scores.masked_fill(~legal, -torch.inf).argsort(dim=1, descending=True)
            actions, prefixes = pibt.step(
                positions, priorities, order.cpu().numpy(), return_prefixes=True
            )
            padded = [p + [-1] * (len(moves) - len(p)) for p in prefixes]
            data.prefixes = torch.tensor(padded, dtype=torch.long, device=device)
            data.legal_mask = legal
            data.old_log_prob = compute_pl_log_prob(logits, data.prefixes, legal)
            steps.append(data.cpu())

            # Last timestep spent off goal + 1, including departures after arrival.
            off_goal = [o["global_xy"] != o["global_target_xy"] for o in obs]
            arrival[off_goal] = t + 1
            obs, _, terminated, truncated, _ = env.step(actions)
            at_goal = np.array([o["global_xy"] == o["global_target_xy"] for o in obs])
            priorities = np.where(at_goal, priorities % 1, priorities + 1)
            if all(terminated) or all(truncated):
                break

        solved = bool(at_goal.all())
        return Rollout(
            steps=steps,
            solved=solved,
            makespan=len(steps),
            max_steps=max_steps,
            goal_fraction=float(at_goal.mean()),
            sum_of_costs=int(arrival.sum()) if solved else 0,
            sum_of_costs_lb=float(lower.sum()),
            makespan_lb=float(lower.max()),
        )
    finally:
        env.close()


def compute_grpo_loss(model, ref_model, batch, clip_eps, beta, alpha, *, return_metrics=False):
    """Clip the prefix ratio, regularize the legal single-action distribution."""
    logits = model(batch)
    legal = batch.legal_mask
    log_prob = compute_pl_log_prob(logits, batch.prefixes, legal)
    ratio = (log_prob - batch.old_log_prob).exp()
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    advantage = batch.advantage[batch.batch]
    policy = -torch.minimum(ratio * advantage, clipped * advantage).mean()

    with torch.no_grad():
        ref = Categorical(logits=ref_model(batch).masked_fill(~legal, -torch.inf))
    current = Categorical(logits=logits.masked_fill(~legal, -torch.inf))
    kl = kl_divergence(ref, current).mean()
    entropy = current.entropy().mean()
    loss = policy + beta * kl - alpha * entropy
    if not return_metrics:
        return loss
    return loss, {
        "loss": loss.detach(),
        "policy_loss": policy.detach(),
        "kl_divergence": kl.detach(),
        "entropy": entropy.detach(),
        "clip_fraction": (ratio != clipped).float().mean(),
    }
