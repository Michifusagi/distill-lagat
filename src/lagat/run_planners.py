from collections import deque

import torch
import torch.nn.functional as F
from pogema import pogema_v0, AnimationMonitor
from typing import Any

from .features import (
    get_cost_to_go_matrices,
    get_pyg_data_from_observations,
)
from .utils import suppress_stdout
from .cs_pibt import CSPIBT, heuristic_order


@suppress_stdout()
def run_full_horizon_planner(planner, grid_config, animation=False):
    env = pogema_v0(grid_config=grid_config)
    if animation:
        env = AnimationMonitor(env)
    obs, infos = env.reset()
    planner.reset_states()

    all_actions = []
    all_observations = []
    all_terminated = []

    while True:
        actions = planner.act(obs)
        all_observations.append(obs)
        all_actions.append(actions)
        obs, rewards, terminated, truncated, infos = env.step(actions)
        all_terminated.append(terminated)

        if all(terminated) or all(truncated):
            break

    return env, all_actions, all_observations, all_terminated


def resolve_preference(preference=None, argmax=False, cs_pibt=False, **_):
    if preference is None:
        return "argmax" if argmax else "sampling"
    if preference in ("heuristic_random", "heuristic_gnn") and not cs_pibt:
        raise ValueError("Heuristic preferences require cs_pibt=true")
    if preference not in ("argmax", "sampling", "heuristic_random", "heuristic_gnn"):
        raise ValueError(f"Unknown preference: {preference}")
    return preference


@torch.no_grad()
def run_neural_policy(
    model,
    grid_config,
    animation: bool = False,
    max_episodes: int = 128,
    device: str = "cpu",
    sampling_temperature: float = 1.0,
    *,
    argmax: bool = False,
    cs_pibt: bool = False,
    preference: str | None = None,
    **_,
):
    preference = resolve_preference(preference, argmax, cs_pibt)
    model.eval()
    env = pogema_v0(grid_config=grid_config)
    if animation:
        env = AnimationMonitor(env)

    obs, infos = env.reset()
    history_size = getattr(model, "stack_size", 1) - 1
    history = deque([obs] * history_size, maxlen=history_size)
    hidden = None
    cost_to_go_matrices = get_cost_to_go_matrices(obs)
    params = dict(
        obs_radius=model.obs_radius,
        cost_to_go_matrices=cost_to_go_matrices,
    )

    all_actions = []
    all_observations = []
    all_terminated = []

    if cs_pibt:
        grid = obs[0]["global_obstacles"]
        pibt = CSPIBT(
            grid=grid,
            moves=grid_config.MOVES,
        )
        priorities = [
            cost_to_go_matrices[i][o["global_xy"]] / grid.size
            for i, o in enumerate(obs)
        ]

    for _ in range(max_episodes):
        logits = None
        if preference != "heuristic_random":
            data = get_pyg_data_from_observations(
                obs, observation_history=history, **params
            ).to(device)
            prediction = model(data, hidden) if hidden is not None else model(data)
            if isinstance(prediction, tuple):
                logits, hidden = prediction
            else:
                logits = prediction

        if cs_pibt:
            positions = [o["global_xy"] for o in obs]
            if preference in ("heuristic_random", "heuristic_gnn"):
                action_order = heuristic_order(
                    positions, pibt.moves, cost_to_go_matrices,
                    scores=None if logits is None else logits.cpu().numpy(),
                )
            elif preference == "argmax":
                # Shuffle each agent's actions before sorting to break only exact ties.
                shuffled = torch.rand(logits.shape, device=logits.device).argsort(dim=-1)
                ranks = logits.gather(-1, shuffled).argsort(
                    dim=-1, descending=True, stable=True
                )
                action_order = shuffled.gather(-1, ranks).cpu().numpy()
            else:
                probs = F.softmax(logits / sampling_temperature, dim=-1)
                action_order = torch.multinomial(
                    probs,
                    num_samples=logits.shape[-1],
                    replacement=False,
                ).cpu().numpy()
            actions = pibt.step(positions, priorities, action_order)

        # naive CS
        elif preference == "argmax":
            actions = logits.argmax(dim=-1).cpu().numpy()
        else:
            probs = F.softmax(logits / sampling_temperature, dim=-1).detach().cpu()
            actions = torch.multinomial(probs, num_samples=1).squeeze(-1).numpy()

        # Save trajectory
        all_observations.append(obs)
        all_actions.append(actions)
        history.append(obs)

        # Advance the environment
        obs, rewards, terminated, truncated, infos = env.step(actions)
        all_terminated.append(terminated)

        # update priority
        if cs_pibt:
            for i, o in enumerate(obs):
                if o["global_xy"] != o["global_target_xy"]:
                    priorities[i] += 1
                else:
                    priorities[i] %= 1

        if all(terminated) or all(truncated):
            break

    return env, all_actions, all_observations, all_terminated


def get_sum_of_costs(all_actions, all_observations, all_terminated) -> int:
    if not all(all_terminated[-1]):
        return 0
    cost = 0
    N = len(all_observations[0])
    T = len(all_observations)
    for i in range(N):
        c = T
        for t in reversed(range(T)):
            obs = all_observations[t][i]
            if obs["global_xy"] != obs["global_target_xy"]:
                break
            c = t
        cost += c
    return cost


def get_makespan(all_actions, all_observations, all_terminated) -> int:
    if not all(all_terminated[-1]):
        return 0
    return len(all_actions)


def get_solution_quality(
    all_actions, all_observations, all_terminated, **_
) -> dict[str, Any]:
    res = (all_actions, all_observations, all_terminated)
    D = get_cost_to_go_matrices(all_observations[0])
    dist_start_goal = [D[i][o["global_xy"]] for i, o in enumerate(all_observations[0])]
    sum_of_costs_lb = sum(dist_start_goal)
    makespan_lb = max(dist_start_goal)

    sum_of_costs = get_sum_of_costs(*res)
    makespan = get_makespan(*res)

    return dict(
        solved=all(all_terminated[-1]),
        sum_of_costs=get_sum_of_costs(*res),
        sum_of_costs_lb=sum_of_costs_lb,
        sum_of_costs_subopt=sum_of_costs / sum_of_costs_lb,
        makespan=makespan,
        makespan_lb=makespan_lb,
        makespan_subopt=makespan / makespan_lb,
    )
