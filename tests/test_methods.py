"""Each method's update against an independent calculation (spec §3.3, §4.4)."""

import math
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from torch import Tensor, nn
from torch.nn.functional import cross_entropy

from ebrain.cl.regularizers import OnlineEWC, SynapticIntelligence
from ebrain.cl.replay import Exemplars
from ebrain.cl.runner import check_supported
from ebrain.cl.strategies import StepContext, agem, derpp, er, er_ace

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
DIM, CLASSES = 6, 4


def _data(n: int, seed: int, low: int = 0, high: int = CLASSES) -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, DIM, generator=gen), torch.randint(low, high, (n,), generator=gen)


def _model(seed: int = 0) -> nn.Linear:
    torch.manual_seed(seed)
    return nn.Linear(DIM, CLASSES)


def _no_mask(logits: Tensor, _: Tensor) -> Tensor:
    return logits


def _context(model: nn.Module, draws: list[Exemplars], alpha: float = 0.0, beta: float = 0.0):  # type: ignore[no-untyped-def]
    queue = iter(draws)
    return StepContext(
        forward=model,
        restrict=_no_mask,
        draw=lambda: next(queue),
        draw_earlier=lambda: next(queue),
        parameters=list(model.parameters()),
        alpha=alpha,
        beta=beta,
    )


def _grads(model: nn.Module) -> Tensor:
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


def _grad_of(model: nn.Module, loss: Tensor) -> Tensor:
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss, list(model.parameters()))])


def test_er_averages_over_the_joined_batch() -> None:
    model = _model()
    (x, y), (ox, oy) = _data(8, 1), _data(4, 2)
    er(_context(model, [Exemplars(ox, oy, None)]), x, y, True)
    expected = (8 * cross_entropy(model(x), y) + 4 * cross_entropy(model(ox), oy)) / 12
    assert torch.allclose(_grads(model), _grad_of(model, expected), atol=1e-6)


def test_er_ace_current_batch_does_not_push_absent_classes() -> None:
    model = _model()
    x, y = _data(8, 1, low=2)  # classes 2 and 3 only
    er_ace(_context(model, []), x, y, False)
    assert model.weight.grad is not None
    assert torch.equal(model.weight.grad[:2], torch.zeros(2, DIM))
    assert bool((model.weight.grad[2:] != 0).all())


def test_er_ace_replay_uses_every_class() -> None:
    model = _model()
    (x, y), (ox, oy) = _data(8, 1, low=2), _data(4, 2, high=2)
    er_ace(_context(model, [Exemplars(ox, oy, None)]), x, y, True)
    expected = cross_entropy(model(x)[:, 2:], y - 2) + cross_entropy(model(ox), oy)
    assert torch.allclose(_grads(model), _grad_of(model, expected), atol=1e-6)


def test_derpp_matches_its_formula_and_ignores_outputs_that_did_not_exist() -> None:
    model = _model()
    (x, y), (ox, oy), (lx, ly) = _data(8, 1), _data(4, 2), _data(4, 3)
    stored = torch.full((4, CLASSES + 2), math.nan)  # room for a head that does not exist yet
    stored[:, :CLASSES] = torch.randn(4, CLASSES)
    stored[:2, 2:] = math.nan  # two exemplars were stored when only classes 0 and 1 existed
    draws = [Exemplars(ox, oy, stored), Exemplars(lx, ly, stored)]
    _, logits = derpp(_context(model, draws, alpha=0.3, beta=0.7), x, y, True)
    now = model(ox)
    squares = [(now[i, c] - stored[i, c]) ** 2 for i in range(4) for c in range(2 if i < 2 else 4)]
    expected = (
        cross_entropy(model(x), y)
        + 0.3 * torch.stack(squares).mean()
        + 0.7 * cross_entropy(model(lx), ly)
    )
    assert torch.allclose(_grads(model), _grad_of(model, expected), atol=1e-6)
    assert logits is not None
    assert torch.equal(logits, model(x).detach())


@pytest.mark.parametrize("conflict", [True, False])
def test_agem_projects_only_conflicting_gradients(conflict: bool) -> None:
    model = _model()
    x, y = _data(8, 1)
    # The same inputs with rotated labels pull the other way; with the same labels they agree.
    old = Exemplars(x, (y + 1) % CLASSES if conflict else y, None)
    current = _grad_of(model, cross_entropy(model(x), y))
    reference = _grad_of(model, cross_entropy(model(old.x), old.y))
    assert (float(current @ reference) < 0) == conflict
    agem(_context(model, [old]), x, y, True)
    if conflict:
        expected = current - (current @ reference) / (reference @ reference) * reference
        assert float(_grads(model) @ reference) == pytest.approx(0.0, abs=1e-5)
        assert torch.allclose(_grads(model), expected, atol=1e-6)
    else:
        assert torch.allclose(_grads(model), current, atol=1e-6)


def test_fisher_is_the_mean_squared_per_sample_gradient() -> None:
    model = nn.Sequential(_model(), nn.BatchNorm1d(CLASSES), nn.Dropout(0.5)).train()
    x, y = _data(40, 1)
    fisher = OnlineEWC(model, lam=1.0, gamma=1.0, restrict=_no_mask).fisher(x, y)
    assert model.training  # the estimate runs in eval mode and restores the state
    model.eval()
    squares = [
        _grad_of(model, cross_entropy(model(x[i : i + 1]), y[i : i + 1])) ** 2 for i in range(40)
    ]
    flat = torch.cat([fisher[n].flatten() for n, _ in model.named_parameters()])
    assert torch.allclose(flat, torch.stack(squares).mean(0), atol=1e-6)


def test_ewc_penalty_gradient_accumulation_and_decay() -> None:
    model = _model()
    ewc = OnlineEWC(model, lam=10.0, gamma=0.5, restrict=_no_mask)
    first, second = _data(20, 1), _data(20, 2)
    f1 = ewc.fisher(*first)
    ewc.end_task(*first)
    assert ewc.penalty().item() == 0.0  # at the anchor
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1)
    by_hand = 5.0 * sum(float((f * 0.1**2).sum()) for f in f1.values())
    assert ewc.penalty().item() == pytest.approx(by_hand, rel=1e-4)
    model.zero_grad(set_to_none=True)
    ewc.before_step()
    assert torch.allclose(_grads(model), _grad_of(model, ewc.penalty()), atol=1e-6)
    f2 = ewc.fisher(*second)
    ewc.end_task(*second)
    assert torch.allclose(ewc.importance["weight"], 0.5 * f1["weight"] + f2["weight"])


def _stiff_quadratic(update: str, lam: float, steps: int) -> tuple[Tensor, Tensor]:
    """SGD with momentum on ``sum(slope * theta)`` plus an EWC penalty. Returns the end point and
    the exact minimizer, ``anchor - slope / (lam * F)``."""
    model = nn.Linear(3, 1, bias=False)
    nn.init.zeros_(model.weight)
    lr, momentum = 0.03, 0.9
    ewc = OnlineEWC(
        model, lam, 1.0, _no_mask, step_size=lr / (1 - momentum) if update == "proximal" else None
    )
    ewc.importance = {"weight": torch.tensor([[0.01, 0.5, 2.0]])}
    ewc._snapshot()
    slope = torch.tensor([[1.0, -2.0, 0.5]])
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    for _ in range(steps):
        model.weight.grad = slope.clone()
        ewc.before_step()
        opt.step()
        ewc.after_step()
    return model.weight.detach(), -slope / (lam * ewc.importance["weight"])


@pytest.mark.parametrize("update", ["gradient", "proximal"])
def test_both_ewc_updates_reach_the_same_minimum(update: str) -> None:
    end, minimum = _stiff_quadratic(update, lam=30.0, steps=3000)  # lr * lam * F = 1.8: stable
    assert torch.allclose(end, minimum, rtol=1e-2)


def test_only_the_proximal_update_survives_a_stiff_penalty() -> None:
    end, _ = _stiff_quadratic("gradient", lam=100.0, steps=300)  # lr * lam * F = 6 > 3.8
    assert not bool(end.abs().max() < 1e3)
    end, minimum = _stiff_quadratic("proximal", lam=1000.0, steps=3000)
    assert torch.allclose(end, minimum, rtol=1e-2)


def test_parameters_added_after_the_snapshot_have_no_penalty() -> None:
    """Required test 3 of spec §5: new parameters are free until the next boundary."""
    model = nn.ModuleList([_model(0)])
    ewc = OnlineEWC(model, 10.0, 1.0, _no_mask)
    ewc.importance = {n: torch.ones_like(p) for n, p in model.named_parameters()}
    ewc._snapshot()
    model.append(_model(1))
    with torch.no_grad():
        for p in model[1].parameters():
            p.add_(1.0)
    assert ewc.penalty().item() == 0.0
    ewc.before_step()
    assert all(p.grad is None for p in model[1].parameters())
    before = [p.detach().clone() for p in model[1].parameters()]
    ewc.step_size = 1.0
    ewc.after_step()
    assert all(torch.equal(b, p) for b, p in zip(before, model[1].parameters(), strict=True))


def test_si_importance_follows_the_path_integral() -> None:
    model = _model()
    si = SynapticIntelligence(model, c=2.0, xi=0.1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    start = model.weight.detach().clone()
    path = torch.zeros_like(start)
    for step in range(5):
        x, y = _data(8, step)
        opt.zero_grad()
        cross_entropy(model(x), y).backward()
        assert model.weight.grad is not None
        path += 0.1 * model.weight.grad**2  # -g * delta with plain SGD
        si.before_step()
        opt.step()
        si.after_step()
    si.end_task(x, y)
    moved = (model.weight.detach() - start) ** 2
    assert torch.allclose(si.importance["weight"], path / (moved + 0.1), rtol=1e-4)
    with torch.no_grad():
        model.weight.add_(0.1)
    expected = 2.0 * float((si.importance["weight"] * 0.01).sum())
    assert si.penalty().item() == pytest.approx(expected, rel=1e-3)


def test_si_importance_excludes_the_penalty_gradient() -> None:
    model = _model()
    si = SynapticIntelligence(model, c=100.0, xi=0.1)
    si.importance = {n: torch.ones_like(p) for n, p in model.named_parameters()}
    si.anchor = {n: p.detach() - 1.0 for n, p in model.named_parameters()}
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)  # no task-loss gradient at all
    si.before_step()
    opt.step()
    si.after_step()
    assert all(float(v.abs().max()) == 0.0 for v in si._path.values())


@pytest.mark.parametrize("name", sorted(p.stem for p in (CONFIG_DIR / "reference").glob("*.yaml")))
def test_reference_configs_compose_to_the_published_protocol(name: str) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose("config", overrides=[f"+reference={name}"])
    check_supported(cfg)
    assert cfg.cl_method.name == name
    assert (cfg.benchmark.name, cfg.benchmark.batch_size) == ("seq_mnist", 10)
    assert (cfg.model.name, cfg.optimizer.momentum) == ("mlp", 0.0)
    assert cfg.model.head == ("expanding" if name == "pnn" else "fixed")
    if name[-3:].isdigit():
        assert cfg.cl_method.replay.buffer_size == int(name[-3:])
