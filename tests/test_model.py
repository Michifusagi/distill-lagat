from pathlib import Path
import yaml

from lagat.features import get_cost_to_go_matrices, get_pyg_data_from_observations
from lagat.model import GNNPlanner
from lagat.utils import evaluate_trajectory
from pogema import pogema_v0, GridConfig
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from torch_geometric.data import Data
from torch_geometric.nn import summary

torch.set_printoptions(precision=2, linewidth=200)


@torch.no_grad()
def test_model():
    # data preparation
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
    obs, infos = env.reset()
    cost_to_go_matrices = get_cost_to_go_matrices(obs)
    data = get_pyg_data_from_observations(
        obs,
        obs_radius=obs_radius,
        cost_to_go_matrices=cost_to_go_matrices,
    )

    model_cfg_file = Path(__file__).parents[1] / "scripts/conf/model/gnn_planner.yaml"
    with open(model_cfg_file) as f:
        model_cfg = yaml.safe_load(f)

    model = instantiate(model_cfg)
    model.eval()
    print(model_cfg)
    print(summary(model, data))


def test_batched_gnn_preserves_trajectory_loss_and_gradients():
    model = GNNPlanner(obs_radius=1, dim_hidden=8)
    trajectory = [
        Data(
            x=torch.randn(2, 2, 3, 3),
            edge_index=torch.tensor([[0, 1, 0], [0, 1, 1]]),
            edge_attr=torch.randn(3, 3),
            y=torch.tensor([0, t]),
        )
        for t in range(3)
    ]

    hidden = None
    predictions = []
    for graph in trajectory:
        logits, hidden = model(graph, hidden)
        predictions.append(logits)
    logits = torch.cat(predictions)
    labels = torch.cat([graph.y for graph in trajectory])
    expected_loss = F.cross_entropy(logits, labels)
    expected_accuracy = (logits.argmax(dim=-1) == labels).sum().item() / labels.numel()
    parameters = tuple(model.parameters())
    expected_gradients = torch.autograd.grad(expected_loss, parameters)

    loss, accuracy = evaluate_trajectory(
        model.encode_graph, model.decode_graph_sequence, trajectory, "cpu", 2
    )
    gradients = torch.autograd.grad(loss, parameters)
    torch.testing.assert_close(loss, expected_loss)
    assert accuracy == expected_accuracy
    for gradient, expected in zip(gradients, expected_gradients):
        torch.testing.assert_close(gradient, expected, rtol=1e-4, atol=1e-6)
