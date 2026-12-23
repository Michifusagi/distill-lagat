"""Group-wise rollout collection with a fixed policy during each epoch."""

import copy
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from joblib import Parallel, delayed, parallel_config

from .grpo import collect_rollout
from .model import GNNPlanner
from .utils import set_global_seeds


def _collect_group(model, device, task):
    index, instance, seeds = task
    group = []
    for seed in seeds:
        # The GridConfig seed fixes the problem. Only policy sampling changes.
        set_global_seeds(seed)
        group.append(collect_rollout(model, copy.deepcopy(instance), device))
    return index, group


def _init_worker(model_args, num_threads):
    global _policy, _snapshot
    torch.set_num_threads(num_threads)
    _policy = GNNPlanner(**model_args).eval().requires_grad_(False)
    _snapshot = None


def _worker_group(snapshot, task):
    global _snapshot
    # A worker can receive any number of groups and may skip entire epochs.
    if _snapshot != snapshot:
        weights = torch.load(snapshot, map_location="cpu", weights_only=True)
        _policy.load_state_dict(weights)
        _snapshot = snapshot
    return _collect_group(_policy, "cpu", task)


@contextmanager
def rollout_collector(cfg, model):
    """Yield a function that returns (group index, rollouts) in completion order."""
    jobs = min(cfg.n_jobs, cfg.instances_per_epoch)
    if jobs == 1 or cfg.rollout_device != "cpu":
        # No subprocesses for CUDA rollouts or serial debugging.
        policy = model if cfg.rollout_device == cfg.device else copy.deepcopy(model).to(
            cfg.rollout_device
        )

        def serial(epoch, tasks):
            if policy is not model:
                policy.load_state_dict(model.state_dict())
            for task in tasks:
                yield _collect_group(policy, cfg.rollout_device, task)

        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(cfg.num_threads)
            yield serial
        finally:
            torch.set_num_threads(old_threads)
        return

    with TemporaryDirectory(prefix="lagat-grpo-") as tmp, parallel_config(
        backend="loky", inner_max_num_threads=cfg.num_threads
    ), Parallel(
        n_jobs=jobs,
        initializer=_init_worker,
        initargs=(asdict(model), cfg.num_threads),
        batch_size=1,
        return_as="generator_unordered",
    ) as pool:

        def parallel(epoch, tasks):
            # Only the path travels with each task. All workers read the same weights.
            snapshot = Path(tmp) / f"policy-{epoch}.pt"
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, snapshot)
            yield from pool(delayed(_worker_group)(snapshot, task) for task in tasks)
            snapshot.unlink()

        yield parallel
