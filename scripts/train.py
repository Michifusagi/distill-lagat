import os
import pickle
from copy import copy
from loguru import logger
from glob import glob

import hydra
from hydra.utils import call
from omegaconf import OmegaConf
from pathlib import Path
import wandb
from tqdm import tqdm
import torch
import numpy as np
from joblib import Parallel, delayed

from torch_geometric.nn import summary
from lagat.utils import set_global_seeds
import torch.nn.functional as F
from torch.utils.data import ConcatDataset

from lagat.features import get_pyg_datalist_from_one_instance
from hydra.utils import instantiate
from lagat.grid_config_generator import generate_grid_config_from_env
from lagat.run_planners import run_neural_policy as run_model
from lagat.run_planners import run_full_horizon_planner as run_expert


@hydra.main(
    version_base=None,
    config_path="conf",
    config_name="train",
)
def main(cfg):
    log_dir = Path(hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"])

    # setup wandb
    os.environ["WANDB_SILENT"] = "true"
    wandb.init(
        project=cfg.project,
        dir=log_dir,
        name=str(log_dir).split("/")[-1],
        mode="online" if cfg.wandb else "disabled",
        config=OmegaConf.to_container(cfg, resolve=True),
    )

    set_global_seeds(cfg.seed)
    logger.info(f"device={cfg.device}, seed={cfg.seed}, logdir={log_dir}")

    if cfg.save_animation:
        (log_dir / "animation").mkdir(parents=True, exist_ok=True)

    # load dataset
    if cfg.dataset_dir is None:
        target_dir = Path(__file__).parents[1] / "outputs/imitation_learning_dataset"
        dataset_dir = sorted(
            [p for p in target_dir.iterdir() if p.is_dir() and p.stem.startswith("20")]
        )[-1]
        logger.info(f"dataset_dir is not specified, so use {dataset_dir}")
    else:
        dataset_dir = Path(cfg.dataset_dir)
    dataset_fpaths = list(
        sorted(map(Path, glob(f"{dataset_dir}/**/*.pkl", recursive=True)))
    )
    logger.info(f"found {len(dataset_fpaths)} files")

    # load dataset
    def load_file(fpath):
        with open(fpath, "rb") as f:
            trajectories = pickle.load(f)
        if any(
            not isinstance(trajectory, list) or not trajectory
            for trajectory in trajectories
        ):
            raise ValueError(
                f"Expected nonempty trajectories in {fpath}. Reconvert the expert data."
            )
        return trajectories

    pyg_dataset_list = [
        r
        for r in tqdm(
            Parallel(return_as="generator", n_jobs=cfg.n_jobs)(
                [delayed(load_file)(fpath) for fpath in dataset_fpaths]
            ),
            desc="load pickle files",
            total=len(dataset_fpaths),
        )
    ]
    pyg_dataset = []
    for d in pyg_dataset_list:
        pyg_dataset.extend(d)

    if not pyg_dataset:
        raise ValueError(f"No trajectories found in {dataset_dir}")
    logger.info(f"load {len(pyg_dataset)} trajectories in total")
    sample = pyg_dataset[0][0]
    jit_trace_data = {
        key: sample[key].clone().cpu() for key in ("x", "edge_index", "edge_attr")
    }

    obs_radius = (sample.x.size(-1) - 1) // 2
    logger.info(f"{obs_radius=}")

    # data loader preparation
    dataset_train, dataset_val = call(cfg.dataset_split, pyg_dataset)
    dataloader_train = call(cfg.dataloader, dataset_train)
    dataloader_val = call(cfg.dataloader, dataset_val, shuffle=False)
    logger.info(f"data size: train={len(dataset_train)}, val={len(dataset_val)}")

    # define model
    model = call(cfg.model, obs_radius=obs_radius).to(cfg.device)
    print(summary(model, sample.clone().to(cfg.device)))
    model = torch.compile(model)  # speed up

    # learning metrics
    optimizer = call(cfg.optimizer, model.parameters())
    scheduler = call(cfg.scheduler, optimizer)

    # data aggregation by online expert
    oe = cfg.online_evaluation
    expert = instantiate(cfg.expert) if oe.use and oe.dataset_aggregation else None
    grid_config_generator = instantiate(cfg.grid_config)
    pyg_dataset_oe = []

    # stats
    stats = dict()
    stats["loss/best"] = np.inf
    stats["acc/best"] = 0
    stats["success/best"] = 0
    stats["dataset_size/train"] = len(dataloader_train.dataset)

    def evaluate_trajectory(trajectory):
        hidden = None
        step_losses = []
        correct = 0
        num_actions = 0
        for step in trajectory:
            # Keep the graph stored in the dataset on its original device.
            data = copy(step).to(cfg.device)
            logits, hidden = model(data, hidden)
            step_losses.append(F.cross_entropy(logits, data.y))
            correct += (logits.argmax(dim=-1) == data.y).sum()
            num_actions += data.y.numel()
        return torch.stack(step_losses).mean(), correct.item() / num_actions

    def step_train():
        model.train()
        losses, accuracies = [], []
        for trajectory in tqdm(dataloader_train, desc="step_train", leave=False):
            optimizer.zero_grad()
            loss, acc = evaluate_trajectory(trajectory)
            loss.backward()
            optimizer.step()

            losses.append(loss.item())
            accuracies.append(acc)

        stats["loss/train"] = np.mean(losses)
        stats["acc/train"] = np.mean(accuracies)

    @torch.no_grad()
    def step_val():
        if not len(dataset_val):
            logger.warning("No validation trajectories in the dataset split")
            return
        model.eval()
        losses, accuracies = [], []
        for trajectory in tqdm(dataloader_val, desc="step_val", leave=False):
            loss, acc = evaluate_trajectory(trajectory)
            losses.append(loss.item())
            accuracies.append(acc)
        stats["loss/val"] = np.mean(losses)
        stats["acc/val"] = np.mean(accuracies)

    def step_online_evaluation(epoch: int):
        if epoch % oe.every_epoch != 0 or oe.use is False:
            return

        stats["oe/success_rate"] = 0
        stats["oe/num_model_success"] = 0
        stats["oe/num_new_instances"] = 0
        stats["oe/num_new_configurations"] = 0
        stats["oe/num_expert_failure"] = 0
        with tqdm(desc="online evaluation", total=oe.num_samples, leave=False) as pbar:
            for i in range(oe.num_samples):
                env, all_actions, all_observations, all_terminated = run_model(
                    model,
                    grid_config_generator(np.random.randint(np.iinfo(np.int64).max)),
                    **oe.run_model,
                )
                if cfg.save_animation:
                    target_dir = log_dir / f"animation/{epoch:06d}"
                    target_dir.mkdir(exist_ok=True)
                    env.save_animation(target_dir / f"{i:06d}.svg")

                if all(all_terminated[-1]):
                    stats["oe/num_model_success"] += 1
                elif oe.dataset_aggregation:
                    # online dataset aggregation by running the expert planner
                    env, all_actions, all_observations, all_terminated = run_expert(
                        expert, generate_grid_config_from_env(env)
                    )
                    if all(all_terminated[-1]):
                        pyg_data = get_pyg_datalist_from_one_instance(
                            (all_observations, all_actions, all_terminated),
                            obs_radius=model.obs_radius,
                        )
                        pyg_dataset_oe.append(pyg_data)
                        stats["oe/num_new_instances"] += 1
                        stats["oe/num_new_configurations"] += len(pyg_data)
                    else:
                        stats["oe/num_expert_failure"] += 1
                stats["oe/success_rate"] = stats["oe/num_model_success"] / (i + 1)
                msg = {k: v for k, v in stats.items() if k.startswith("oe")}
                pbar.set_postfix(**msg)
                pbar.update(1)
        stats["success/val"] = stats["oe/num_model_success"] / oe.num_samples
        nonlocal dataloader_train
        if oe.dataset_aggregation:
            dataloader_train = call(
                cfg.dataloader, ConcatDataset([dataset_train, pyg_dataset_oe])
            )
            stats["dataset_size/train"] = len(dataloader_train.dataset)

    @torch.no_grad()
    def update_best():
        model.eval()
        for metric in ["loss", "acc", "success"]:
            if (
                metric in ["acc", "success"]
                and stats.get(f"{metric}/val", 0) > stats[f"{metric}/best"]
            ) or (
                metric in ["loss"]
                and stats.get(f"{metric}/val", np.inf) < stats[f"{metric}/best"]
            ):
                stats[f"{metric}/best"] = stats[f"{metric}/val"]
                model.save(log_dir / f"{metric}_best.pt")
                model_copy = model.reconstruct(log_dir / f"{metric}_best.pt")
                model_copy.eval()
                jit_trace_hidden = jit_trace_data["x"].new_zeros(
                    (jit_trace_data["x"].size(0), model_copy.dim_hidden)
                )
                jit_model = torch.jit.trace(
                    model_copy, (jit_trace_data, jit_trace_hidden)
                )
                jit_model.save(log_dir / f"{metric}_best_jit.pt")

    # main loop
    logger.info(f"start training for {cfg.num_epochs} epochs")
    with tqdm(desc="training", total=cfg.num_epochs) as pbar:
        for epoch in range(1, cfg.num_epochs + 1):
            step_train()
            step_val()
            step_online_evaluation(epoch)
            scheduler.step()
            update_best()
            # update log
            wandb.log(stats)
            msg = {k: v for k, v in stats.items() if not k.startswith("oe")}
            msg["lr"] = scheduler.get_last_lr()[0]
            pbar.set_postfix(**msg)
            pbar.update(1)

    logger.info(f"save results in {log_dir}")
    wandb.finish()


if __name__ == "__main__":
    main()
