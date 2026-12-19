"""Task streams (docs/14-horizon-1-spec.md §3.1).

A seed fixes the class-to-task assignment and the train/validation split. Labels are remapped to
their position in the class order, so task ``i`` owns labels ``[i*k, (i+1)*k)`` and a head that
grows by ``k`` outputs per task stays contiguous.
"""

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

Stats = tuple[tuple[float, ...], tuple[float, ...]]

# Per-channel mean and std of the training images scaled to [0, 1].
NORMALIZATION: dict[str, Stats] = {
    "mnist": ((0.1307,), (0.3081,)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}


@dataclass(frozen=True)
class RawData:
    """Images are uint8 (N, C, H, W); labels are int64 (N,)."""

    train_x: Tensor
    train_y: Tensor
    test_x: Tensor
    test_y: Tensor

    def sha256(self) -> str:
        digest = hashlib.sha256()
        for t in (self.train_x, self.train_y, self.test_x, self.test_y):
            digest.update(t.contiguous().numpy().tobytes())
        return digest.hexdigest()


@dataclass(frozen=True)
class Task:
    index: int
    classes: tuple[int, ...]  # original dataset labels, in head order
    train_x: Tensor
    train_y: Tensor
    val_x: Tensor
    val_y: Tensor
    test_x: Tensor
    test_y: Tensor


@dataclass(frozen=True)
class TaskStream:
    name: str
    tasks: tuple[Task, ...]
    classes_per_task: int

    @property
    def num_classes(self) -> int:
        return len(self.tasks) * self.classes_per_task


def load_raw(dataset: str, root: Path, download: bool = True) -> RawData:
    """Load a benchmark through torchvision (the ``h1`` extra)."""
    from torchvision import datasets

    if dataset == "mnist":
        sets = [datasets.MNIST(root, train=t, download=download) for t in (True, False)]
        xs = [s.data.unsqueeze(1) for s in sets]
        ys = [s.targets.long() for s in sets]
    elif dataset == "cifar100":
        cifar = [datasets.CIFAR100(root, train=t, download=download) for t in (True, False)]
        xs = [torch.from_numpy(s.data).permute(0, 3, 1, 2).contiguous() for s in cifar]
        ys = [torch.tensor(s.targets, dtype=torch.long) for s in cifar]
    else:
        raise ValueError(f"unknown dataset: {dataset}")
    return RawData(xs[0], ys[0], xs[1], ys[1])


def make_stream(
    name: str,
    raw: RawData,
    num_tasks: int,
    classes_per_task: int,
    val_fraction: float,
    seed: int,
    class_order: str = "seeded",
) -> TaskStream:
    """``class_order="natural"`` keeps the label order, as published reference setups do."""
    if class_order not in ("seeded", "natural"):
        raise ValueError(f"unknown class order: {class_order!r}")
    labels = torch.unique(raw.train_y)
    if len(labels) != num_tasks * classes_per_task:
        raise ValueError(
            f"{name}: {len(labels)} classes cannot form {num_tasks} tasks of {classes_per_task}"
        )
    gen = torch.Generator().manual_seed(seed)
    shuffle = torch.randperm(len(labels), generator=gen)
    order = labels[shuffle] if class_order == "seeded" else labels
    position = torch.full((int(labels.max()) + 1,), -1, dtype=torch.long)
    position[order] = torch.arange(len(order))
    train_pos, test_pos = position[raw.train_y], position[raw.test_y]

    tasks = []
    for i in range(num_tasks):
        train_idx = torch.nonzero(train_pos // classes_per_task == i).flatten()
        test_idx = torch.nonzero(test_pos // classes_per_task == i).flatten()
        shuffled = train_idx[torch.randperm(len(train_idx), generator=gen)]
        n_train = int(len(shuffled) * (1 - val_fraction))
        tr, va = shuffled[:n_train], shuffled[n_train:]
        tasks.append(
            Task(
                index=i,
                classes=tuple(order[i * classes_per_task : (i + 1) * classes_per_task].tolist()),
                train_x=raw.train_x[tr],
                train_y=train_pos[tr],
                val_x=raw.train_x[va],
                val_y=train_pos[va],
                test_x=raw.test_x[test_idx],
                test_y=test_pos[test_idx],
            )
        )
    return TaskStream(name, tuple(tasks), classes_per_task)


def steps_per_task(n_train: int, batch_size: int, epochs: int) -> int:
    """The last partial batch of each epoch is dropped."""
    return (n_train // batch_size) * epochs


def batch_indices(
    n: int, batch_size: int, epochs: int, gen: torch.Generator
) -> Iterator[tuple[int, Tensor]]:
    """Yield ``(epoch, indices)``, reshuffled every epoch, dropping the last partial batch."""
    for epoch in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for b in range(n // batch_size):
            yield epoch, perm[b * batch_size : (b + 1) * batch_size]


def crop_flip(x: Tensor, gen: torch.Generator, pad: int = 4) -> Tensor:
    """Per-sample random crop (zero padding) and horizontal flip on a uint8 CPU batch."""
    n, c, h, w = x.shape
    padded = torch.nn.functional.pad(x, (pad, pad, pad, pad))
    top = torch.randint(0, 2 * pad + 1, (n, 1), generator=gen)
    left = torch.randint(0, 2 * pad + 1, (n, 1), generator=gen)
    flip = torch.rand(n, 1, generator=gen) < 0.5
    rows = top + torch.arange(h)
    cols = left + torch.where(flip, torch.arange(w - 1, -1, -1), torch.arange(w))
    return padded[
        torch.arange(n)[:, None, None, None],
        torch.arange(c)[None, :, None, None],
        rows[:, None, :, None],
        cols[:, None, None, :],
    ]


def normalize(x: Tensor, stats: Stats | None, device: torch.device) -> Tensor:
    """Scale uint8 images to [0, 1], then standardize each channel if ``stats`` is given."""
    scaled = x.to(device).float() / 255.0
    if stats is None:
        return scaled
    mean, std = stats
    shape = (1, -1, 1, 1)
    return (scaled - torch.tensor(mean, device=device).view(shape)) / torch.tensor(
        std, device=device
    ).view(shape)
