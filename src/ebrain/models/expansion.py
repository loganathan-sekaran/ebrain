"""Parameter-isolation and expansion baselines (docs/14-horizon-1-spec.md §3.3).

All three keep the interface of ``ContinualClassifier``, so the runner treats them alike. What a
task learned stays fixed afterwards: Progressive Nets and DER freeze whole networks, PackNet
freezes a subset of the weights.
"""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from ebrain.models.mlp import MLP
from ebrain.models.resnet import ContinualClassifier, ReducedResNet18

Backbone = ReducedResNet18 | MLP


def _freeze(module: nn.Module) -> None:
    module.eval()  # also stops BatchNorm statistics
    for p in module.parameters():
        p.requires_grad_(False)


class Lateral(nn.Module):
    """Adds features of earlier columns to a layer's input: one learned scale per column, then a
    projection to the layer's width (a 1x1 convolution for images)."""

    def __init__(self, width: int, columns: int, spatial: bool) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.full((columns,), 1.0 / columns))
        self.project: nn.Module = (
            nn.Conv2d(width * columns, width, 1, bias=False)
            if spatial
            else nn.Linear(width * columns, width, bias=False)
        )

    def forward(self, own: Tensor, earlier: list[Tensor]) -> Tensor:
        scaled = [s * h for s, h in zip(self.scale.unbind(), earlier, strict=True)]
        out: Tensor = own + self.project(torch.cat(scaled, dim=1))
        return out


class ProgressiveNet(ContinualClassifier):
    """Progressive Neural Networks (Rusu et al. 2016): a new column per task, fed by the frozen
    earlier columns. Task-incremental only, since the task selects the column."""

    def __init__(
        self,
        backbone: Backbone,
        classes_per_task: int,
        dropout: float,
        xavier_head: bool,
        new_backbone: Callable[[int], Backbone],
    ) -> None:
        super().__init__(backbone, classes_per_task, dropout, xavier_head)
        self.columns = nn.ModuleList([backbone])
        self.laterals = nn.ModuleList([nn.ModuleList()])
        self._new_backbone = new_backbone

    def add_head(self, seed: int) -> list[nn.Parameter]:
        if not self.heads:
            return super().add_head(seed)
        device = next(self.parameters()).device
        for group in (self.columns, self.laterals, self.heads):
            _freeze(group)
        column = self._new_backbone(seed).to(device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            n, widths = len(self.columns), column.layer_widths
            spatial = isinstance(column, ReducedResNet18)
            # One per input of layers 1..L-1, and one for the pooled features that feed the head.
            laterals = [Lateral(w, n, spatial) for w in widths[:-1]]
            laterals.append(Lateral(widths[-1], n, spatial=False))
        block = nn.ModuleList(laterals).to(device)
        self.columns.append(column)
        self.laterals.append(block)
        return [*column.parameters(), *block.parameters(), *super().add_head(seed)]

    def train(self, mode: bool = True) -> "ProgressiveNet":
        super().train(mode)
        for frozen in self.columns[:-1]:
            frozen.eval()
        return self

    def forward(self, x: Tensor) -> Tensor:
        columns = [c for c in self.columns if isinstance(c, ReducedResNet18 | MLP)]
        states = [x] * len(columns)
        depth = len(columns[0].layer_widths)
        for index in range(depth + 1):
            incoming = states
            states = []
            for k, column in enumerate(columns):
                h = incoming[k]
                if index > 0:
                    h = column.pool(h) if index == depth else h
                    if k > 0:
                        block = self.laterals[k]
                        assert isinstance(block, nn.ModuleList)
                        earlier = [
                            c.pool(s) if index == depth else s
                            for c, s in zip(columns[:k], incoming[:k], strict=True)
                        ]
                        h = block[index - 1](h, earlier)
                states.append(h if index == depth else column.layer(index, h))
        return torch.cat(
            [head(self.dropout(h)) for head, h in zip(self.heads, states, strict=True)], dim=1
        )

    def backbone_params(self) -> int:
        return sum(p.numel() for m in (self.columns, self.laterals) for p in m.parameters())


class PackNet(ContinualClassifier):
    """PackNet (Mallya & Lazebnik 2018): train on the free weights, keep the largest of them for the
    task, zero the rest, retrain the kept ones, then freeze them. Task-incremental only.

    Each task keeps an equal share of every convolution and linear weight matrix of the backbone.
    Pruning happens once, so the last ``retrain_frac`` of the task's steps are the retraining.
    Everything else in the backbone (BatchNorm and biases) is kept separately for each task. The
    paper fixes it after the first task instead, which works from a pretrained network. From
    scratch, later tasks refill the pruned weights without working normalization, and training
    diverged on every Split-CIFAR-100 seed.
    """

    def __init__(
        self,
        backbone: Backbone,
        classes_per_task: int,
        dropout: float,
        xavier_head: bool,
        num_tasks: int,
        retrain_frac: float,
    ) -> None:
        super().__init__(backbone, classes_per_task, dropout, xavier_head)
        self.num_tasks = num_tasks
        self.retrain_frac = retrain_frac
        self.packed = {
            f"{name}.weight": m.weight
            for name, m in backbone.named_modules()
            if isinstance(m, nn.Conv2d | nn.Linear)
        }
        # 0 = free, t + 1 = kept by task t
        self.owner = {n: torch.zeros_like(w, dtype=torch.uint8) for n, w in self.packed.items()}
        self._trainable: dict[str, Tensor] = {}
        self._fixed: dict[str, Tensor] = {}
        self._full: dict[str, Tensor] | None = None
        packed = {id(w) for w in self.packed.values()}
        state = backbone.state_dict(keep_vars=True)
        self.private = {n: t for n, t in state.items() if id(t) not in packed}
        self._private_of: list[dict[str, Tensor]] = []  # one entry per finished task

    @property
    def task(self) -> int:
        return len(self.heads) - 1

    def add_head(self, seed: int) -> list[nn.Parameter]:
        params = super().add_head(seed)
        for head in list(self.heads)[:-1]:
            _freeze(head)
        self._hold({n: o == 0 for n, o in self.owner.items()})
        return params

    def _hold(self, trainable: dict[str, Tensor]) -> None:
        """From now on, only ``trainable`` weights may change during this task."""
        self._trainable = trainable
        self._fixed = {n: w.detach().clone() for n, w in self.packed.items()}

    @torch.no_grad()
    def begin_step(self, done: int, total: int) -> None:
        if self.task < self.num_tasks - 1 and done == total - max(
            1, round(total * self.retrain_frac)
        ):
            kept = {}
            for name, w in self.packed.items():
                free = self.owner[name] == 0
                keep = round(int(free.sum()) / (self.num_tasks - self.task))
                score = torch.where(free, w.abs(), -1.0).flatten()
                mask = torch.zeros_like(score, dtype=torch.bool)
                mask[score.topk(keep).indices] = True
                kept[name] = mask.view_as(w)
                w.masked_fill_(free & ~kept[name], 0.0)
            self._hold(kept)

    @torch.no_grad()
    def after_step(self) -> None:
        # Restoring also undoes momentum and weight decay, which would move frozen weights.
        for name, w in self.packed.items():
            w.copy_(torch.where(self._trainable[name], w, self._fixed[name]))

    def end_task(self) -> None:
        for name, mask in self._trainable.items():
            self.owner[name][mask] = self.task + 1
        self._private_of.append({n: t.detach().clone() for n, t in self.private.items()})

    @torch.no_grad()
    def select_task(self, index: int | None) -> None:
        if self._full is not None:
            for name, t in [*self.packed.items(), *self.private.items()]:
                t.copy_(self._full[name])
            self._full = None
        if index is not None:
            everything = {**self.packed, **self.private}
            self._full = {n: t.detach().clone() for n, t in everything.items()}
            for name, t in self.private.items():
                t.copy_(self._private_of[index][name])
            for name, w in self.packed.items():
                owner = self.owner[name]
                w.masked_fill_((owner == 0) | (owner > index + 1), 0.0)

    @property
    def state_nbytes(self) -> int:
        private = [t for per_task in self._private_of for t in per_task.values()]
        return sum(t.nbytes for t in [*self.owner.values(), *private])


class ExpandableRepresentation(ContinualClassifier):
    """DER (Yan et al. 2021) without its pruning step: a new feature extractor per task, with the
    earlier ones frozen, and one classifier over all features and classes. Class-incremental.

    Each task has two phases. First the new extractor and the classifier train on the current and
    replayed samples, with an auxiliary classifier that separates the new classes from each other
    and from all old ones. Then, for the last ``classifier_frac`` of the steps, only the classifier
    is trained, from scratch, on replayed samples, to remove its bias to new classes.
    """

    def __init__(
        self,
        backbone: Backbone,
        classes_per_task: int,
        dropout: float,
        xavier_head: bool,
        new_backbone: Callable[[int], Backbone],
        classifier_frac: float,
    ) -> None:
        super().__init__(backbone, classes_per_task, dropout, xavier_head)
        self.extractors = nn.ModuleList([backbone])
        self.classifier_frac = classifier_frac
        self.auxiliary: nn.Linear | None = None
        self.balancing = False
        self._new_backbone = new_backbone
        self._seed = 0

    def add_head(self, seed: int) -> list[nn.Parameter]:
        """Grow the classifier to the new features and classes, keeping the old weights."""
        device = next(self.parameters()).device
        self._seed, self.balancing = seed, False
        new: list[nn.Parameter] = []
        if self.heads:
            for old in self.extractors:
                _freeze(old)
            extractor = self._new_backbone(seed).to(device)
            self.extractors.append(extractor)
            new += list(extractor.parameters())
        n = len(self.extractors)
        width = self.backbone.out_features
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            head = nn.Linear(width * n, self.classes_per_task * n)
            auxiliary = nn.Linear(width, self.classes_per_task + 1) if n > 1 else None
        if self.heads:
            previous = self.heads[0]
            assert isinstance(previous, nn.Linear)
            rows, cols = previous.weight.shape
            with torch.no_grad():
                head.weight[:rows, :cols] = previous.weight.cpu()
                head.bias[:rows] = previous.bias.cpu()
        self.heads = nn.ModuleList([head.to(device)])
        self.auxiliary = None if auxiliary is None else auxiliary.to(device)
        new += list(head.parameters())
        if self.auxiliary is not None:
            new += list(self.auxiliary.parameters())
        return new

    def train(self, mode: bool = True) -> "ExpandableRepresentation":
        super().train(mode)
        for frozen in self.extractors if self.balancing else self.extractors[:-1]:
            frozen.eval()
        return self

    def begin_step(self, done: int, total: int) -> None:
        if len(self.extractors) > 1 and done == total - max(1, round(total * self.classifier_frac)):
            self.balancing = True
            _freeze(self.extractors)
            self.train()
            head = self.heads[0]
            assert isinstance(head, nn.Linear)
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                torch.manual_seed(self._seed + 1)
                fresh = nn.Linear(head.in_features, head.out_features)
                head.weight.copy_(fresh.weight)
                head.bias.copy_(fresh.bias)

    def end_task(self) -> None:
        self.auxiliary = None  # used only to train the new extractor

    def features(self, x: Tensor) -> list[Tensor]:
        return [extractor(x) for extractor in self.extractors]

    def forward_with_auxiliary(self, x: Tensor) -> tuple[Tensor, Tensor | None]:
        parts = self.features(x)
        logits: Tensor = self.heads[0](self.dropout(torch.cat(parts, dim=1)))
        return logits, None if self.auxiliary is None else self.auxiliary(parts[-1])

    def forward(self, x: Tensor) -> Tensor:
        logits: Tensor = self.heads[0](self.dropout(torch.cat(self.features(x), dim=1)))
        return logits

    def backbone_params(self) -> int:
        return sum(p.numel() for p in self.extractors.parameters())
