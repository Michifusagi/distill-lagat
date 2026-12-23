"""Process-local policy and evaluation state for the fixed-scenario benchmark."""

import time
from zlib import crc32

import torch
from hydra.utils import instantiate
from pogema import GridConfig

from .run_planners import get_solution_quality, resolve_preference, run_neural_policy
from .utils import set_global_seeds


def init_worker(cfg):
    # Keep state in an importable module so loky tasks share it within a process.
    global _cfg, _model
    torch.set_num_threads(cfg.num_threads)
    _cfg = cfg
    _model = instantiate(cfg.model).to(cfg.device).eval()


def evaluate(case):
    cfg, model = _cfg, _model
    map_name, scen, grid, starts, goals, ref = case
    n = len(starts)
    # Keep policy randomness independent of evaluation order and earlier rollouts.
    seed = crc32(f"{cfg.seed}/{map_name}/{scen}/{n}".encode())
    set_global_seeds(seed)
    config = GridConfig(
        map=grid,
        size=len(grid),
        agents_xy=starts,
        targets_xy=goals,
        num_agents=n,
        seed=seed,
        obs_radius=model.obs_radius,
        observation_type="MAPF",
        collision_system="soft",
        on_target="nothing",
        max_episode_steps=cfg.max_episode_steps,
    )
    start = time.perf_counter()
    _, actions, observations, terminated = run_neural_policy(model, config, **cfg.run_model)
    elapsed = time.perf_counter() - start
    quality = get_solution_quality(actions, observations, terminated)
    solved = bool(quality["solved"])
    preference = resolve_preference(**cfg.run_model)
    row = dict(
        map_name=map_name, scen=scen, num_agents=n, seed=seed,
        variant=cfg.model.variant, checkpoint=cfg.model.fpath,
        stack_size=model.stack_size, preference=preference,
        argmax=preference == "argmax",
        cs_pibt=cfg.run_model.cs_pibt, temperature=cfg.run_model.sampling_temperature,
        solved=solved, steps=len(actions), elapsed_sec=elapsed,
        lacam3_seed=ref["seed"], lacam3_solved=bool(ref["solved"]),
    )
    for metric, key in (("soc", "sum_of_costs"), ("makespan", "makespan")):
        value = quality[key] if solved else None
        lower = quality[f"{key}_lb"]
        baseline = ref[metric] if row["lacam3_solved"] else None
        row[metric] = value
        row[f"{metric}_lb"] = lower
        row[f"{metric}_over_lb"] = value / lower if solved and lower > 0 else None
        row[f"lacam3_{metric}"] = baseline
        row[f"{metric}_over_lacam3"] = (
            value / baseline if solved and baseline is not None and baseline > 0 else None
        )
    return row
