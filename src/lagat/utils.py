import sys
import os
from contextlib import contextmanager
import numpy as np
import random
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch


def set_global_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate_trajectory(encode_graph, decode_sequence, trajectory, device, steps_per_batch):
    if steps_per_batch < 1:
        raise ValueError("gnn_steps_per_batch must be at least 1")

    hidden = None
    losses = []
    correct = 0
    num_actions = 0
    num_agents = trajectory[0].x.size(0)
    for start in range(0, len(trajectory), steps_per_batch):
        steps = trajectory[start : start + steps_per_batch]
        if any(step.x.size(0) != num_agents for step in steps):
            raise ValueError("The number of agents must be constant within a trajectory")
        batch = Batch.from_data_list(steps).to(device)
        logits, hidden = decode_sequence(encode_graph(batch), len(steps), hidden)
        losses.append(F.cross_entropy(logits, batch.y, reduction="sum"))
        correct += (logits.argmax(dim=-1) == batch.y).sum()
        num_actions += batch.y.numel()

    return torch.stack(losses).sum() / num_actions, correct.item() / num_actions


@contextmanager
def suppress_stdout():
    saved_stdout = sys.stdout
    try:
        sys.stdout = open(os.devnull, "w")
        yield
    finally:
        sys.stdout.close()
        sys.stdout = saved_stdout
