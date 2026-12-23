"""Scalar rewards for complete MAPF rollouts. Selected via Hydra's reward group."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .grpo import Rollout


def makespan_reward(rollout: "Rollout", eta: float = 0.5) -> float:
    if rollout.solved:
        return 1.0 + eta * (1.0 - rollout.makespan / rollout.max_steps)
    return -1.0 + eta * rollout.goal_fraction


def soc_reward(rollout: "Rollout", eta: float = 0.5) -> float:
    if rollout.solved:
        efficiency = (
            rollout.sum_of_costs_lb / rollout.sum_of_costs
            if rollout.sum_of_costs else 1.0
        )
        return 1.0 + eta * efficiency
    return -1.0 + eta * rollout.goal_fraction


def binary_reward(rollout: "Rollout") -> float:
    return 1.0 if rollout.solved else -1.0


def combined_reward(rollout: "Rollout", eta: float = 0.5, soc_weight: float = 0.5) -> float:
    """Interpolate between makespan (0) and SOC (1) without changing failure reward."""
    if not 0 <= soc_weight <= 1:
        raise ValueError("soc_weight must be between 0 and 1")
    return (1 - soc_weight) * makespan_reward(rollout, eta) + soc_weight * soc_reward(
        rollout, eta
    )
