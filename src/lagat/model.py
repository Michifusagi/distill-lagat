import torch
from pathlib import Path
import yaml
import torch.nn as nn
import torch_geometric


from dataclasses import asdict, dataclass
from typing import ClassVar


@dataclass(eq=False, repr=False)
class GNNPlanner(nn.Module):
    obs_radius: int = 5
    dim_hidden: int = 128
    num_encoder_layers: int = 2
    num_gnn_layers: int = 3
    num_decoder_layers: int = 2
    heads: int = 1

    # should be aligned with observations
    num_channels: int = 2
    edge_dim: int = 3
    num_classes: int = 5
    stack_size: ClassVar[int] = 1

    def __post_init__(self) -> None:
        super().__init__()

        # encoder
        fov_size = self.obs_radius * 2 + 1
        dim_first_layer = self.num_channels * self.stack_size * fov_size**2
        layers = [nn.Flatten(1)]
        for i in range(self.num_encoder_layers):
            layers.extend(
                [
                    nn.Linear(
                        self.dim_hidden if i > 0 else dim_first_layer, self.dim_hidden
                    ),
                    nn.ReLU(),
                ]
            )
        self.encoder = nn.Sequential(*layers)

        # GNN
        self.gnn = torch_geometric.nn.models.GAT(
            in_channels=self.dim_hidden,
            hidden_channels=self.dim_hidden // self.heads,
            num_layers=self.num_gnn_layers,
            out_channels=self.dim_hidden,
            v2=True,
            edge_dim=self.edge_dim,
            add_self_loops=False,
            heads=self.heads,
            concat=True,
        )

        # decoder
        layers = []
        for _ in range(self.num_decoder_layers):
            layers.extend(
                [
                    nn.Linear(self.dim_hidden, self.dim_hidden),
                    nn.ReLU(),
                ]
            )
        layers.append(nn.Linear(self.dim_hidden, self.num_classes))
        self.decoder = nn.Sequential(*layers)

    def encode_graph(self, data) -> torch.Tensor:
        x_enc = self.encoder(data["x"])
        x_comm = self.gnn(
            x_enc, edge_index=data["edge_index"], edge_attr=data["edge_attr"]
        )
        return x_comm + x_enc

    def forward(self, data, **_) -> torch.Tensor:
        return self.decoder(self.encode_graph(data))

    def save(self, filename: Path | str) -> None:
        torch.save(self.state_dict(), filename)
        with open(f"{filename}_hypra.yaml", "w") as f:
            yaml.dump(asdict(self), f)

    @classmethod
    def reconstruct(cls, fpath: Path | str, device: str = "cpu", **kwargs):
        with open(f"{fpath}_hypra.yaml", "r") as f:
            model = cls(**{**yaml.safe_load(f), **kwargs})
        model.load_state_dict(torch.load(fpath, map_location=device, weights_only=True))
        return model


@dataclass(eq=False, repr=False)
class StackingPlanner(GNNPlanner):
    stack_size: int = 1

    def __post_init__(self) -> None:
        if self.stack_size not in (1, 2, 3):
            raise ValueError(f"stack_size must be 1, 2, or 3, got {self.stack_size}")
        super().__post_init__()


@dataclass(eq=False, repr=False)
class GRUPlanner(GNNPlanner):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.gru = nn.GRUCell(self.dim_hidden, self.dim_hidden)

    def forward(
        self, data, hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encode_graph(data)
        if hidden is None:
            hidden = encoded.new_zeros((encoded.size(0), self.dim_hidden))
        hidden = self.gru(encoded, hidden)
        return self.decoder(hidden), hidden


def load_evaluation_model(fpath: Path | str, device: str = "cpu", variant: str = "base"):
    planners = {"base": GNNPlanner, "stacking": StackingPlanner, "gru": GRUPlanner}
    if variant not in planners:
        raise ValueError(
            f"Unknown model variant {variant!r}. Choose base, stacking, or gru."
        )
    return planners[variant].reconstruct(fpath, device=device)
