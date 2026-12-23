from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch_geometric.data import Batch, Data

from lagat.grpo import (
    compute_advantages,
    compute_grpo_loss,
    compute_pl_log_prob,
    get_legal_action_mask,
)


@pytest.mark.parametrize("name,success,failure", [
    ("binary", 1.0, -1.0),
    ("makespan", 1.25, -0.625),
    ("soc", 1.375, -0.625),
    ("combined", 1.3125, -0.625),
])
def test_reward_selection(name, success, failure):
    directory = Path(__file__).resolve().parents[1] / "scripts/conf"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        cfg = compose(config_name="train_grpo", overrides=[f"reward={name}"])
    reward = instantiate(cfg.reward)
    rollout = SimpleNamespace(
        solved=True, makespan=64, max_steps=128, goal_fraction=1.0,
        sum_of_costs=100, sum_of_costs_lb=75,
    )
    assert reward(rollout) == success
    rollout.solved = False
    rollout.goal_fraction = 0.75
    assert reward(rollout) == failure


def test_group_advantages():
    group = [SimpleNamespace(reward=r) for r in (1, -1)]
    assert compute_advantages(group) == 1
    assert [r.advantage for r in group] == [1, -1]
    group[1].reward = 1
    assert compute_advantages(group) == 0
    assert [r.advantage for r in group] == [0, 0]


def test_legal_mask():
    grid = np.array([[0, 1], [0, 0]])
    moves = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]
    mask = get_legal_action_mask(grid, [(0, 0), (1, 0)], moves)
    assert mask.tolist() == [[True, False, False, True, False],
                             [True, True, False, False, True]]


def test_prefix_likelihood_and_gradient():
    logits = torch.tensor([[4., 3., 3., 8.], [1., 2., 3., 4.]]).log().requires_grad_()
    legal = torch.tensor([[True, True, True, False], [True, False, False, False]])
    prefix = torch.tensor([[0, 1, -1, -1], [0, -1, -1, -1]])
    logp = compute_pl_log_prob(logits, prefix, legal)
    torch.testing.assert_close(logp.exp(), torch.tensor([0.4 * 0.5, 1.0]))
    logp.sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad[~legal] == 0).all()


def test_initial_ratio_and_masked_loss():
    model = torch.nn.Linear(2, 3)
    ref = torch.nn.Linear(2, 3)
    ref.load_state_dict(model.state_dict())
    graph = Data(
        x=torch.eye(2),
        prefixes=torch.tensor([[0, -1, -1], [1, 0, -1]]),
        legal_mask=torch.tensor([[True, False, False], [True, True, False]]),
        advantage=torch.tensor([1.0]),
    )
    graph.old_log_prob = compute_pl_log_prob(
        model(graph.x).detach(), graph.prefixes, graph.legal_mask
    )
    batch = Batch.from_data_list([graph, graph])
    loss = compute_grpo_loss(
        lambda d: model(d.x), lambda d: ref(d.x), batch, clip_eps=0.2, beta=0.01, alpha=0
    )
    torch.testing.assert_close(loss, torch.tensor(-1.0))
    loss.backward()
    assert torch.isfinite(model.weight.grad).all()
    assert ref.weight.grad is None


def test_rollout_replay():
    from pogema import GridConfig
    from lagat.grpo import collect_rollout
    from lagat.model import GNNPlanner

    model = GNNPlanner(dim_hidden=16, obs_radius=2).eval()
    config = GridConfig(
        size=8, num_agents=3, seed=42, obs_radius=2, max_episode_steps=4,
        observation_type="MAPF", on_target="nothing", collision_system="soft",
    )
    rollout = collect_rollout(model, config)
    assert 1 <= len(rollout.steps) <= 4
    for graph in rollout.steps:
        assert (graph.prefixes[:, 0] >= 0).all()
        replay = compute_pl_log_prob(model(graph), graph.prefixes, graph.legal_mask)
        torch.testing.assert_close(replay, graph.old_log_prob)
