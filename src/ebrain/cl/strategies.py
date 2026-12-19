"""Replay strategies: how one step's gradient is formed (docs/14-horizon-1-spec.md §3.3).

A strategy runs the backward pass for one optimizer step and returns the task loss, plus the raw
logits of the current batch when the buffer should store them. It leaves the gradient in
``p.grad``. Before the first replayed task, every strategy is plain training on the current batch,
except that ER-ACE always restricts the current loss to the classes in the batch.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy

from ebrain.cl.replay import Exemplars


@dataclass(frozen=True)
class StepContext:
    """What a strategy needs from the runner. Tensors are already on the training device."""

    forward: Callable[[Tensor], Tensor]  # raw logits over the current head
    restrict: Callable[[Tensor, Tensor], Tensor]  # apply the scenario's logit mask
    draw: Callable[[], Exemplars]  # a fresh, augmented replay batch
    draw_earlier: Callable[[], Exemplars]  # the same, from earlier tasks only
    parameters: Sequence[nn.Parameter]
    alpha: float
    beta: float


StepResult = tuple[Tensor, Tensor | None]
Strategy = Callable[[StepContext, Tensor, Tensor, bool], StepResult]


def _backward(loss: Tensor) -> None:
    loss.backward()  # type: ignore[no-untyped-call]


def er(ctx: StepContext, x: Tensor, y: Tensor, replaying: bool) -> StepResult:
    """Experience replay (Chaudhry et al. 2019): one loss over the joined batch."""
    if replaying:
        old = ctx.draw()
        x, y = torch.cat([x, old.x]), torch.cat([y, old.y])
    loss = cross_entropy(ctx.restrict(ctx.forward(x), y), y)
    _backward(loss)
    return loss.detach(), None


def er_ace(ctx: StepContext, x: Tensor, y: Tensor, replaying: bool) -> StepResult:
    """ER-ACE (Caccia et al. 2022): the current batch competes only among its own classes, so new
    classes do not push down the logits of old ones. Replay uses all classes seen."""
    logits = ctx.restrict(ctx.forward(x), y)
    present = torch.zeros(logits.shape[1], dtype=torch.bool, device=logits.device)
    present[y] = True
    loss = cross_entropy(logits.masked_fill(~present, float("-inf")), y)
    if replaying:
        old = ctx.draw()
        loss = loss + cross_entropy(ctx.restrict(ctx.forward(old.x), old.y), old.y)
    _backward(loss)
    return loss.detach(), None


def derpp(ctx: StepContext, x: Tensor, y: Tensor, replaying: bool) -> StepResult:
    """DER++ (Buzzega et al. 2020): match stored logits on one replay batch (weight alpha), and fit
    the labels of a second, independent one (weight beta)."""
    raw = ctx.forward(x)
    loss = cross_entropy(ctx.restrict(raw, y), y)
    if replaying:
        old = ctx.draw()
        assert old.logits is not None
        now = ctx.restrict(ctx.forward(old.x), old.y)
        # Compare only outputs that existed when the logits were stored and that the scenario uses.
        stored = old.logits[:, : now.shape[1]]  # the buffer reserves room for later heads
        valid = stored.isfinite() & now.isfinite()
        gap = torch.where(valid, now, 0.0) - torch.where(valid, stored, 0.0)
        loss = loss + ctx.alpha * gap.square().sum() / valid.sum()
        labelled = ctx.draw()
        loss = loss + ctx.beta * cross_entropy(
            ctx.restrict(ctx.forward(labelled.x), labelled.y), labelled.y
        )
    _backward(loss)
    return loss.detach(), raw.detach()


def agem(ctx: StepContext, x: Tensor, y: Tensor, replaying: bool) -> StepResult:
    """A-GEM (Chaudhry et al. 2019): if the step would raise the loss on earlier tasks, project its
    gradient onto the plane where, to first order, that loss stays constant."""
    if not replaying:
        return er(ctx, x, y, False)
    old = ctx.draw_earlier()
    _backward(cross_entropy(ctx.restrict(ctx.forward(old.x), old.y), old.y))
    reference = [None if p.grad is None else p.grad.clone() for p in ctx.parameters]
    for p in ctx.parameters:
        p.grad = None
    loss, _ = er(ctx, x, y, False)
    pairs = [
        (p.grad, g)
        for p, g in zip(ctx.parameters, reference, strict=True)
        if p.grad is not None and g is not None
    ]
    dot = torch.stack([(g * ref).sum() for g, ref in pairs]).sum()
    if dot < 0:
        norm = torch.stack([ref.square().sum() for ref in reference if ref is not None]).sum()
        for p, ref in zip(ctx.parameters, reference, strict=True):
            if ref is not None:
                step = ref * (dot / norm)
                p.grad = -step if p.grad is None else p.grad - step
    return loss, None


STRATEGIES: dict[str, Strategy] = {"er": er, "er_ace": er_ace, "derpp": derpp, "agem": agem}
