"""Reservoir replay buffer with a fixed, method-independent budget (spec §3.1)."""

from typing import NamedTuple

import torch
from torch import Tensor


class Exemplars(NamedTuple):
    x: Tensor
    y: Tensor
    logits: Tensor | None  # NaN where the output did not exist yet when the logits were stored


class ReservoirBuffer:
    """Uniform sample of everything offered so far (Vitter's Algorithm R).

    Callers offer each training sample once, on its first presentation. Images stay uint8.
    With ``logit_width``, each exemplar also keeps the model's logits from that moment (DER++).
    """

    def __init__(self, capacity: int, seed: int, logit_width: int | None = None) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.offered = 0
        self._gen = torch.Generator().manual_seed(seed)
        self._x: Tensor | None = None
        self._y = torch.empty(0, dtype=torch.long)
        self._logits = (
            None if logit_width is None else torch.full((capacity, logit_width), float("nan"))
        )

    def __len__(self) -> int:
        return min(self.offered, self.capacity)

    def add(self, x: Tensor, y: Tensor, logits: Tensor | None = None) -> None:
        if (logits is None) != (self._logits is None):
            raise ValueError("logits must be given exactly when the buffer stores them")
        if self._x is None:
            self._x = torch.empty((self.capacity, *x.shape[1:]), dtype=x.dtype)
            self._y = torch.empty(self.capacity, dtype=torch.long)
        for i in range(len(x)):
            slot = self.offered
            if slot >= self.capacity:
                slot = int(torch.randint(0, self.offered + 1, (1,), generator=self._gen))
            if slot < self.capacity:
                self._x[slot] = x[i]
                self._y[slot] = y[i]
                if self._logits is not None and logits is not None:
                    self._logits[slot] = float("nan")
                    self._logits[slot, : logits.shape[1]] = logits[i]
            self.offered += 1

    def sample(self, n: int, below_label: int | None = None) -> Exemplars:
        """Up to ``n`` distinct exemplars, optionally only those with labels below a bound.

        Labels follow the task order, so a task's first label as the bound means "earlier tasks".
        """
        if self._x is None:
            raise RuntimeError("cannot sample from an empty buffer")
        pool = torch.arange(len(self))
        if below_label is not None:
            pool = pool[self.labels < below_label]
        idx = pool[torch.randperm(len(pool), generator=self._gen)[:n]]
        return Exemplars(
            self._x[idx], self._y[idx], None if self._logits is None else self._logits[idx]
        )

    @property
    def labels(self) -> Tensor:
        return self._y[: len(self)]

    @property
    def nbytes(self) -> int:
        """Bytes of the allocated images and labels, filled or not. Logits are separate."""
        return 0 if self._x is None else self._x.nbytes + self._y.nbytes

    @property
    def logit_nbytes(self) -> int:
        return 0 if self._logits is None else self._logits.nbytes
