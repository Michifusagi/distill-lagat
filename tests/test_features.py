import numpy as np
import pytest
import torch
from pogema import pogema_v0, GridConfig, AnimationMonitor

from lagat.features import (
    get_cost_to_go_matrices,
    get_pyg_data_from_observations,
    get_pyg_datalist_from_one_instance,
)
from lagat.model import GNNPlanner
from lagat.run_planners import run_neural_policy

torch.set_printoptions(precision=2, linewidth=200)


def test_feature():
    obs_radius = 5
    grid_config = GridConfig(
        num_agents=2,
        obs_radius=obs_radius,
        seed=0,
        observation_type="MAPF",
        on_target="nothing",
        density=0.2,
    )
    env = pogema_v0(grid_config=grid_config)
    env = AnimationMonitor(env)
    obs, infos = env.reset()
    print()
    env.render()
    cost_to_go_matrices = get_cost_to_go_matrices(obs)
    data = get_pyg_data_from_observations(
        obs,
        obs_radius=obs_radius,
        cost_to_go_matrices=cost_to_go_matrices,
    )
    print(data)
    print("node_feature=")
    print(data.x)
    print("edge_index=")
    print(data.edge_index)
    print("edge_attr=")
    print(data.edge_attr)


@pytest.mark.parametrize(
    ("stack_size", "frame_indices"),
    [
        (1, [(0,), (1,), (2,), (3,)]),
        (2, [(0, 0), (0, 1), (1, 2), (2, 3)]),
        (3, [(0, 0, 0), (0, 0, 1), (0, 1, 2), (1, 2, 3)]),
    ],
)
def test_stacked_observations(monkeypatch, stack_size, frame_indices):
    obs_radius = 1
    observations = []
    for t in range(4):
        agents = np.zeros((3, 3))
        agents[t // 3, t % 3] = 1
        observations.append(
            [
                {
                    "agents": agents,
                    "global_xy": (2, t + 1),
                    "global_target_xy": (4, 4),
                    "global_obstacles": np.zeros((6, 6)),
                }
            ]
        )

    class ReplayEnvironment:
        def reset(self):
            self.frames = iter(observations)
            return next(self.frames), {}

        def step(self, actions):
            frame = next(self.frames, None)
            return frame, [0], [frame is None], [False], {}

    monkeypatch.setattr("lagat.run_planners.pogema_v0", lambda **_: ReplayEnvironment())
    model = GNNPlanner(obs_radius=obs_radius, stack_size=stack_size)
    rollout_inputs = []
    model.register_forward_pre_hook(lambda _, args: rollout_inputs.append(args[0]))
    run_neural_policy(model, grid_config=None, max_episodes=len(observations))

    actions = [[0], [1], [2], [3]]
    converted = get_pyg_datalist_from_one_instance(
        (observations, actions, None), obs_radius, stack_size
    )
    single_frames = [
        get_pyg_data_from_observations(frame, obs_radius)
        for frame in observations
    ]

    assert len(rollout_inputs) == len(converted) == len(frame_indices)
    for t, indices in enumerate(frame_indices):
        expected = torch.cat([single_frames[i].x for i in indices], dim=1)
        torch.testing.assert_close(converted[t].x, expected)
        torch.testing.assert_close(rollout_inputs[t].x, expected)
        torch.testing.assert_close(converted[t].y, torch.tensor(actions[t]))

    if stack_size == 2:
        legacy = get_pyg_data_from_observations(
            observations[1], obs_radius, previous_observations=observations[0]
        )
        torch.testing.assert_close(legacy.x, converted[1].x)
