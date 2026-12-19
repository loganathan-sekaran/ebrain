"""Two-layer MLP used by published Sequential-MNIST results (reproduction checks, spec §3.3)."""

from torch import Tensor, nn


def xavier_(layer: nn.Linear) -> None:
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)


class MLP(nn.Module):
    def __init__(self, in_features: int, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
        )
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                xavier_(layer)
        self.out_features = width

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.net(x)
        return out
