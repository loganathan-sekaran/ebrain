"""Quadratic penalties that anchor important parameters (docs/14-horizon-1-spec.md §3.3, §4.4).

Both keep an importance and an anchor per parameter name, refreshed at every task boundary. A
parameter created after the last boundary has neither, so its penalty is exactly zero until the
next one.
"""

from collections.abc import Callable
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.func import functional_call, grad, vmap
from torch.nn.functional import cross_entropy


class Regularizer(Protocol):
    def before_step(self) -> None:
        """Called with the task-loss gradient in ``p.grad``; adds the penalty gradient."""

    def after_step(self) -> None: ...

    def end_task(self, x: Tensor, y: Tensor) -> None:
        """Consolidate. ``x`` and ``y`` are prepared samples for estimating importance."""

    def penalty(self) -> Tensor: ...

    @property
    def nbytes(self) -> int: ...


class _Anchored:
    """Penalty ``strength * sum(importance * (theta - anchor)^2)``."""

    def __init__(self, model: nn.Module, strength: float) -> None:
        self.model = model
        self.strength = strength
        self.importance: dict[str, Tensor] = {}
        self.anchor: dict[str, Tensor] = {}

    def _params(self) -> dict[str, nn.Parameter]:
        return dict(self.model.named_parameters())

    def penalty(self) -> Tensor:
        total = torch.zeros((), device=next(self.model.parameters()).device)
        for name, p in self._params().items():
            if name in self.importance:
                total = total + (self.importance[name] * (p - self.anchor[name]).square()).sum()
        return self.strength * total

    @torch.no_grad()
    def _add_penalty_gradient(self) -> None:
        for name, p in self._params().items():
            if name in self.importance:
                g = 2 * self.strength * self.importance[name] * (p - self.anchor[name])
                p.grad = g if p.grad is None else p.grad + g

    def _snapshot(self) -> None:
        self.anchor = {n: p.detach().clone() for n, p in self._params().items()}

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for d in (self.importance, self.anchor) for t in d.values())


class OnlineEWC(_Anchored):
    """Online EWC (Schwarz et al. 2018) with the diagonal empirical Fisher (spec §4.4).

    Penalty ``(lam / 2) * sum(F * (theta - anchor)^2)`` with ``F <- gamma * F + F_task``.

    ``step_size=None`` adds the penalty's gradient to the task gradient, as published. That is
    unstable for any weight with ``lr * lam * F > 2 * (1 + momentum)``, and F grows over tasks.

    With ``step_size = lr / (1 - momentum)``, the penalty is applied after each optimizer step as
    an exact proximal step, ``theta <- (theta + a * anchor) / (1 + a)`` with ``a = step_size * lam *
    F``. It has the same fixed point as the gradient form and is stable for every ``a >= 0``.
    """

    def __init__(
        self,
        model: nn.Module,
        lam: float,
        gamma: float,
        restrict: Callable[[Tensor, Tensor], Tensor],
        step_size: float | None = None,
    ) -> None:
        super().__init__(model, lam / 2)
        self.step_size = step_size
        self.gamma = gamma
        self._restrict = restrict

    def before_step(self) -> None:
        if self.step_size is None:
            self._add_penalty_gradient()

    @torch.no_grad()
    def after_step(self) -> None:
        if self.step_size is None:
            return
        for name, p in self._params().items():
            if name in self.importance:
                a = 2 * self.strength * self.step_size * self.importance[name]
                p.lerp_(self.anchor[name], a / (1 + a))

    def end_task(self, x: Tensor, y: Tensor) -> None:
        fisher = self.fisher(x, y)
        for name, f in fisher.items():
            old = self.importance.get(name)
            self.importance[name] = f if old is None else self.gamma * old + f
        self._snapshot()

    def fisher(self, x: Tensor, y: Tensor, chunk: int = 32) -> dict[str, Tensor]:
        """Mean over samples of the squared per-sample gradient, with the model in eval mode."""
        was_training = self.model.training
        self.model.eval()
        params = {n: p.detach() for n, p in self._params().items()}
        buffers = dict(self.model.named_buffers())

        def loss(p: dict[str, Tensor], xi: Tensor, yi: Tensor) -> Tensor:
            out = functional_call(self.model, (p, buffers), (xi.unsqueeze(0),))
            return cross_entropy(self._restrict(out, yi.unsqueeze(0)), yi.unsqueeze(0))

        per_sample = vmap(grad(loss), in_dims=(None, 0, 0))
        total = {n: torch.zeros_like(p) for n, p in params.items()}
        for xs, ys in zip(torch.split(x, chunk), torch.split(y, chunk), strict=True):
            for name, g in per_sample(params, xs, ys).items():
                total[name] += g.square().sum(0)
        self.model.train(was_training)
        return {n: t / len(x) for n, t in total.items()}


class SynapticIntelligence(_Anchored):
    """SI (Zenke et al. 2017): importance is each parameter's share of the task-loss decrease along
    its path, ``-sum(g * delta)``, divided by its squared total displacement plus ``xi``."""

    def __init__(self, model: nn.Module, c: float, xi: float) -> None:
        super().__init__(model, c)
        self.xi = xi
        self._path: dict[str, Tensor] = {}
        self._start: dict[str, Tensor] = {}
        self._pending: dict[str, tuple[Tensor, Tensor]] = {}

    @torch.no_grad()
    def before_step(self) -> None:
        for name, p in self._params().items():
            if name not in self._start:  # first step of the run, or a parameter just added
                self._start[name] = p.detach().clone()
                self._path[name] = torch.zeros_like(p)
            if p.grad is not None:
                self._pending[name] = (p.grad.clone(), p.detach().clone())
        self._add_penalty_gradient()

    @torch.no_grad()
    def after_step(self) -> None:
        params = self._params()
        for name, (g, before) in self._pending.items():
            self._path[name] -= g * (params[name] - before)
        self._pending = {}

    @torch.no_grad()
    def end_task(self, x: Tensor, y: Tensor) -> None:
        for name, p in self._params().items():
            if name not in self._start:
                continue
            moved = (p - self._start[name]).square() + self.xi
            gained = self._path[name].clamp_min(0) / moved
            self.importance[name] = self.importance.get(name, torch.zeros_like(p)) + gained
            self._path[name] = torch.zeros_like(p)
            self._start[name] = p.detach().clone()
        self._snapshot()

    @property
    def nbytes(self) -> int:
        # _start equals the anchor after the first boundary, so it is not counted twice.
        return super().nbytes + sum(t.nbytes for t in self._path.values())
