"""Continual-learning metrics (docs/14-horizon-1-spec.md §3.2).

``r[j, i]`` is the test accuracy on task ``i`` after training through task ``j``. Entries with
``i > j`` are not evaluated and must be NaN. All values are fractions in [0, 1].
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from scipy import stats
from torch import Tensor


def _check(r: Tensor) -> int:
    t = r.shape[0]
    if r.shape != (t, t):
        raise ValueError(f"accuracy matrix must be square, got {tuple(r.shape)}")
    seen = torch.tril(torch.ones(t, t, dtype=torch.bool))
    if bool(r[seen].isnan().any()):
        raise ValueError("accuracy matrix has missing entries on or below the diagonal")
    return t


def average_accuracy(r: Tensor) -> float:
    _check(r)
    return float(r[-1].mean())


def backward_transfer(r: Tensor) -> float:
    t = _check(r)
    return float((r[-1, : t - 1] - r.diagonal()[: t - 1]).mean()) if t > 1 else math.nan


def forgetting(r: Tensor) -> float:
    """Mean drop from the best earlier accuracy; ``l`` ranges over ``i <= l < T``."""
    t = _check(r)
    if t == 1:
        return math.nan
    drops = [r[i : t - 1, i].max() - r[-1, i] for i in range(t - 1)]
    return float(torch.stack(drops).mean())


def learning_accuracy(r: Tensor) -> float:
    _check(r)
    return float(r.diagonal().mean())


def forward_transfer_st(r: Tensor, single_task: Tensor) -> float:
    """FWT_ST: mean of ``r[i, i] - s[i]`` over tasks after the first. Task-incremental only."""
    t = _check(r)
    if single_task.shape != (t,):
        raise ValueError(f"expected {t} single-task accuracies, got {tuple(single_task.shape)}")
    return float((r.diagonal()[1:] - single_task[1:]).mean()) if t > 1 else math.nan


def summarize(r: Tensor) -> dict[str, float]:
    return {
        "acc": average_accuracy(r),
        "bwt": backward_transfer(r),
        "forgetting": forgetting(r),
        "learning_accuracy": learning_accuracy(r),
    }


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float
    n: int


def mean_ci(values: Sequence[float], level: float = 0.95) -> Interval:
    """Two-sided Student-t interval for the mean. For a gate, pass per-seed paired differences."""
    n = len(values)
    if n < 2:
        raise ValueError("a confidence interval needs at least 2 values")
    x = torch.tensor(values, dtype=torch.float64)
    if bool(x.isnan().any()):
        raise ValueError("values contain NaN")
    mean = float(x.mean())
    half = float(stats.t.ppf(0.5 + level / 2, n - 1)) * float(x.std()) / math.sqrt(n)
    return Interval(mean, mean - half, mean + half, n)
