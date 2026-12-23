"""Fine-tune a Base GNN on groups of sampled CS-PIBT rollouts."""

import copy
import csv
import time
from contextlib import nullcontext
from pathlib import Path
from statistics import mean

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate, to_absolute_path
from loguru import logger
from omegaconf import OmegaConf
from torch_geometric.loader import DataLoader
from tqdm import trange

from lagat.grpo import collect_rollout, compute_advantages, compute_grpo_loss
from lagat.model import GNNPlanner
from lagat.utils import set_global_seeds


def start_tracking(cfg, output):
    if not cfg.wandb:
        return nullcontext()

    import wandb

    return wandb.init(
        project=cfg.project,
        dir=str(output),
        name=f"{cfg.reward._target_.split('.')[-1]}-{output.name}",
        config=OmegaConf.to_container(cfg, resolve=True),
    )


def collect_epoch(cfg, model, generate, reward_fn, rng):
    rollouts, deviations = [], []
    for _ in trange(cfg.instances_per_epoch, desc="Collecting groups"):
        instance = generate(int(rng.integers(2**31)))
        group = [
            collect_rollout(model, copy.deepcopy(instance), cfg.device)
            for _ in range(cfg.group_size)
        ]
        for rollout in group:
            rollout.reward = float(reward_fn(rollout))
        deviations.append(compute_advantages(group))
        rollouts.extend(group)

    graphs = []
    for rollout in rollouts:
        for graph in rollout.steps:
            graph.advantage = torch.tensor([rollout.advantage], dtype=torch.float32)
            graphs.append(graph)

    metrics = {
        "reward": mean(r.reward for r in rollouts),
        "group_reward_std": mean(deviations),
        "zero_advantage_fraction": mean(s == 0 for s in deviations),
        "success_rate": mean(r.solved for r in rollouts),
        "goal_fraction": mean(r.goal_fraction for r in rollouts),
    }
    for key in ("sum_of_costs", "makespan"):
        ratios = [
            getattr(r, key) / getattr(r, key + "_lb")
            for r in rollouts if r.solved and getattr(r, key + "_lb") > 0
        ]
        metrics[key + "_over_lb"] = mean(ratios) if ratios else None
    return graphs, metrics


def update_policy(cfg, model, ref_model, optimizer, graphs):
    loader = DataLoader(graphs, batch_size=cfg.batch_size, shuffle=True)
    totals = {}
    decisions = 0
    grad_norms = []
    # Keep inference behavior identical to collection while enabling gradients.
    model.eval()
    for _ in range(cfg.update_epochs):
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = compute_grpo_loss(
                model, ref_model, batch.to(cfg.device), return_metrics=True, **cfg.loss
            )
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.max_grad_norm, error_if_nonfinite=True
            )
            optimizer.step()
            # Each graph contains one decision per agent, with varying agent counts.
            decisions += batch.num_nodes
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0) + value * batch.num_nodes
            grad_norms.append(grad_norm.detach())
    averages = {key: (total / decisions).item() for key, total in totals.items()}
    averages["grad_norm"] = torch.stack(grad_norms).mean().item()
    return averages


@hydra.main(version_base=None, config_path="conf", config_name="train_grpo")
def main(cfg):
    if cfg.group_size < 2:
        raise ValueError("GRPO requires group_size >= 2")
    if min(cfg.num_epochs, cfg.instances_per_epoch, cfg.update_epochs,
           cfg.batch_size, cfg.grid_config.max_episode_steps) < 1:
        raise ValueError("Training counts and episode length must be positive")

    set_global_seeds(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    output = Path(HydraConfig.get().runtime.output_dir)
    model = GNNPlanner.reconstruct(to_absolute_path(cfg.checkpoint)).to(cfg.device).eval()
    if cfg.grid_config.obs_radius != model.obs_radius:
        raise ValueError("grid_config.obs_radius must match checkpoint obs_radius")
    ref_model = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    reward_fn = instantiate(cfg.reward)
    generate = instantiate(cfg.grid_config)
    logger.info(f"Reward={cfg.reward._target_}, output={output}")

    with start_tracking(cfg, output) as run, (output / "metrics.csv").open("w", newline="") as f:
        for epoch in range(1, cfg.num_epochs + 1):
            start = time.perf_counter()
            graphs, metrics = collect_epoch(cfg, model, generate, reward_fn, rng)
            update_start = time.perf_counter()
            metrics["rollout_time"] = update_start - start
            metrics.update(update_policy(cfg, model, ref_model, optimizer, graphs))
            metrics["update_time"] = time.perf_counter() - update_start
            del graphs
            model.save(output / "last.pt")
            row = {"epoch": epoch, **metrics}
            if epoch == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            logger.info(row)
            if run is not None:
                run.log(row, step=epoch)


if __name__ == "__main__":
    main()
