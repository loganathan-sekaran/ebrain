"""Track A backbone: reduced ResNet-18 (docs/14-horizon-1-spec.md §2) with an expanding head."""

import torch
from torch import Tensor, nn

from ebrain.models.mlp import MLP, xavier_


class BasicBlock(nn.Module):
    def __init__(self, in_width: int, width: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_width, width, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_width != width:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_width, width, 1, stride, bias=False), nn.BatchNorm2d(width)
            )

    def forward(self, x: Tensor) -> Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(out)) + self.shortcut(x))


class ReducedResNet18(nn.Module):
    """Stage widths nf * (1, 2, 4, 8). Each stage is a ModuleList, so later growth can append
    blocks without renaming existing parameters."""

    def __init__(self, in_channels: int, nf: int = 20, stage4_width: int | None = None) -> None:
        super().__init__()
        widths = [nf, 2 * nf, 4 * nf, stage4_width or 8 * nf]
        self.conv1 = nn.Conv2d(in_channels, nf, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(nf)
        self.stages = nn.ModuleList()
        prev = nf
        for k, width in enumerate(widths):
            stride = 1 if k == 0 else 2
            self.stages.append(
                nn.ModuleList([BasicBlock(prev, width, stride), BasicBlock(width, width, 1)])
            )
            prev = width
        self.out_features = prev
        self.layer_widths = widths

    def layer(self, index: int, x: Tensor) -> Tensor:
        """Stage ``index``; the first also applies the stem."""
        if index == 0:
            x = torch.relu(self.bn1(self.conv1(x)))
        stage = self.stages[index]
        assert isinstance(stage, nn.ModuleList)
        for block in stage:
            x = block(x)
        return x

    def pool(self, x: Tensor) -> Tensor:
        return x.mean(dim=(2, 3))

    def forward(self, x: Tensor) -> Tensor:
        for index in range(len(self.layer_widths)):
            x = self.layer(index, x)
        return self.pool(x)


class ContinualClassifier(nn.Module):
    """Backbone, dropout, and one linear block per task.

    Concatenating the blocks gives the single expanding head (class-incremental). Restricting the
    logits to one task's block gives that task's own head (task-incremental).
    """

    def __init__(
        self,
        backbone: ReducedResNet18 | MLP,
        classes_per_task: int,
        dropout: float,
        xavier_head: bool = False,
    ) -> None:
        super().__init__()
        self.xavier_head = xavier_head
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList()
        self.classes_per_task = classes_per_task

    def add_head(self, seed: int) -> list[nn.Parameter]:
        """Append the next task's outputs. Its initialization depends only on ``seed``, so runs
        paired by seed start every task from the same head weights."""
        device = next(self.backbone.parameters()).device
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            head = nn.Linear(self.backbone.out_features, self.classes_per_task)
            if self.xavier_head:
                xavier_(head)
        self.heads.append(head.to(device))
        return list(head.parameters())

    def forward(self, x: Tensor) -> Tensor:
        z = self.dropout(self.backbone(x))
        return torch.cat([head(z) for head in self.heads], dim=1)

    def begin_step(self, done: int, total: int) -> None:
        """Called before each optimizer step of a task. Methods with phases switch here."""

    def after_step(self) -> None:
        """Called after each optimizer step."""

    def end_task(self) -> None:
        """Called after a task's last optimizer step."""

    def select_task(self, index: int | None) -> None:
        """Evaluate as the network of task ``index``; ``None`` returns to training state."""

    @property
    def state_nbytes(self) -> int:
        """Bytes of continual-learning state other than parameters."""
        return 0

    def backbone_params(self) -> int:
        """Parameter count for the growth budget; the head is excluded."""
        return sum(p.numel() for p in self.backbone.parameters())


def restrict_to_task(logits: Tensor, labels: Tensor, classes_per_task: int) -> Tensor:
    """Task-incremental logits: mask every class outside each sample's own task."""
    own = labels.unsqueeze(1) // classes_per_task
    task_of_class = torch.arange(logits.shape[1], device=logits.device) // classes_per_task
    return logits.masked_fill(task_of_class.unsqueeze(0) != own, float("-inf"))
