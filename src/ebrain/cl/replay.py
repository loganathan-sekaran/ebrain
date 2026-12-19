"""Reservoir replay buffer with a fixed, method-independent budget (spec §3.1)."""

import torch
from torch import Tensor


class ReservoirBuffer:
    """Uniform sample of everything offered so far (Vitter's Algorithm R).

    Callers offer each training sample once, on its first presentation. Images stay uint8.
    """

    def __init__(self, capacity: int, seed: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.offered = 0
        self._gen = torch.Generator().manual_seed(seed)
        self._x: Tensor | None = None
        self._y = torch.empty(0, dtype=torch.long)

    def __len__(self) -> int:
        return min(self.offered, self.capacity)

    def add(self, x: Tensor, y: Tensor) -> None:
        if self._x is None:
            self._x = torch.empty((self.capacity, *x.shape[1:]), dtype=x.dtype)
            self._y = torch.empty(self.capacity, dtype=torch.long)
        for xi, yi in zip(x, y, strict=True):
            slot = self.offered
            if slot >= self.capacity:
                slot = int(torch.randint(0, self.offered + 1, (1,), generator=self._gen))
            if slot < self.capacity:
                self._x[slot] = xi
                self._y[slot] = yi
            self.offered += 1

    def sample(self, n: int) -> tuple[Tensor, Tensor]:
        """Up to ``n`` distinct exemplars."""
        if self._x is None:
            raise RuntimeError("cannot sample from an empty buffer")
        idx = torch.randperm(len(self), generator=self._gen)[:n]
        return self._x[idx], self._y[idx]

    @property
    def labels(self) -> Tensor:
        return self._y[: len(self)]

    @property
    def nbytes(self) -> int:
        """Bytes of the allocated budget, filled or not."""
        return 0 if self._x is None else self._x.nbytes + self._y.nbytes
