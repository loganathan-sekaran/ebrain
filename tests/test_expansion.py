"""Progressive Nets, PackNet and DER (Yan et al. 2021): what each guarantees (spec §3.3)."""

from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import DictConfig

from ebrain.cl.runner import Run, check_supported, run
from ebrain.cl.streams import RawData
from ebrain.models.expansion import ExpandableRepresentation, PackNet, ProgressiveNet
from synthetic import make_raw, small_cfg

TASK_IL = "scenario=task_incremental"


@pytest.fixture(scope="module")
def raw() -> RawData:
    return make_raw()


def _train_task(r: Run, index: int) -> None:
    task = r.stream.tasks[index]
    r._add_head(index)
    r._train(task.train_x, task.train_y, r._steps_for(task), task=index)


def _state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in module.state_dict().items()}


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("method", ["progressive", "packnet"])
def test_earlier_tasks_never_change(method: str, raw: RawData, tmp_path: Path) -> None:
    """Zero forgetting by construction, also with momentum and weight decay, which would move
    frozen weights if they were only given a zero gradient."""
    cfg = small_cfg(method, TASK_IL, "optimizer.weight_decay=0.01", "benchmark.epochs_per_task=2")
    result = run(cfg, raw, tmp_path / "events.jsonl")
    assert result["bwt"] == 0.0
    assert result["forgetting"] == 0.0
    r = torch.tensor(result["accuracy_matrix"])
    assert torch.equal(r[2, :2], r.diagonal()[:2])


def test_progressive_columns_freeze_and_feed_the_next_one(raw: RawData) -> None:
    r = Run(small_cfg("progressive", TASK_IL), raw)
    model = r.model
    assert isinstance(model, ProgressiveNet)
    _train_task(r, 0)
    first, one_column = _state(model.columns[0]), model.backbone_params()
    _train_task(r, 1)
    assert _same(first, _state(model.columns[0]))
    assert model.backbone_params() > 2 * one_column  # a second column plus its laterals
    x = r._prepare(r.stream.tasks[1].test_x[:8], None)
    model.eval()
    before = model(x)
    with torch.no_grad():
        for p in model.columns[0].parameters():
            p.add_(0.5)
    assert not torch.allclose(model(x)[:, 2:], before[:, 2:])  # column 2 depends on column 1


def test_packnet_gives_every_task_an_equal_share(raw: RawData) -> None:
    r = Run(small_cfg("packnet", TASK_IL), raw)
    model = r.model
    assert isinstance(model, PackNet)
    for index in range(3):
        _train_task(r, index)
    for owner in model.owner.values():
        counts = owner.flatten().long().bincount(minlength=4).tolist()
        assert counts[0] == 0  # nothing left over after the last task
        assert max(counts[1:]) - min(counts[1:]) <= 1


def test_packnet_prunes_the_smallest_weights_and_retrains_the_rest(raw: RawData) -> None:
    r = Run(small_cfg("packnet", TASK_IL), raw)
    model = r.model
    assert isinstance(model, PackNet)
    r._add_head(0)
    name, w = next(iter(model.packed.items()))
    order = w.detach().abs().flatten().argsort(descending=True)
    keep = round(w.numel() / 3)
    model.begin_step(done=0, total=10)
    assert bool((w != 0).all())  # not the pruning step
    model.begin_step(done=8, total=10)
    assert set(torch.nonzero(w.flatten()).flatten().tolist()) == set(order[:keep].tolist())
    with torch.no_grad():
        w.add_(1.0)
    model.after_step()
    kept = model._trainable[name]
    assert bool((w[~kept] == 0).all())
    assert bool((w[kept] != 0).all())


def test_packnet_evaluates_each_task_with_its_own_weights(raw: RawData) -> None:
    r = Run(small_cfg("packnet", TASK_IL), raw)
    model = r.model
    assert isinstance(model, PackNet)
    for index in range(2):
        _train_task(r, index)
    full = _state(model)
    model.select_task(0)
    for name, w in model.packed.items():
        assert bool((w[model.owner[name] != 1] == 0).all())
    assert model.private  # BatchNorm weights and statistics
    assert all(torch.equal(t, model._private_of[0][n]) for n, t in model.private.items())
    assert not _same(model._private_of[0], model._private_of[1])
    model.select_task(None)
    assert _same(full, _state(model))


def test_der_freezes_old_extractors_and_keeps_old_classifier_weights(raw: RawData) -> None:
    r = Run(small_cfg("der"), raw)
    model = r.model
    assert isinstance(model, ExpandableRepresentation)
    _train_task(r, 0)
    old_head, first = _state(model.heads[0]), _state(model.extractors[0])
    r._add_head(1)
    head = _state(model.heads[0])
    width = model.backbone.out_features
    assert head["weight"].shape == (4, 2 * width)
    assert torch.equal(head["weight"][:2, :width], old_head["weight"])
    assert torch.equal(head["bias"][:2], old_head["bias"])
    task = r.stream.tasks[1]
    r._train(task.train_x, task.train_y, r._steps_for(task), task=1)
    assert _same(first, _state(model.extractors[0]))
    assert not _same(head, _state(model.heads[0]))


def test_der_last_phase_trains_only_the_classifier(raw: RawData) -> None:
    r = Run(small_cfg("der"), raw)
    model = r.model
    assert isinstance(model, ExpandableRepresentation)
    _train_task(r, 0)
    r._add_head(1)
    model.train()
    model.begin_step(done=7, total=10)
    assert not model.balancing
    model.begin_step(done=8, total=10)
    assert model.balancing
    extractors, head = _state(model.extractors), _state(model.heads[0])
    task = r.stream.tasks[1]
    r._train(task.train_x, task.train_y, 1, task=1)
    assert _same(extractors, _state(model.extractors))
    assert not _same(head, _state(model.heads[0]))


def test_der_retains_more_than_fine_tuning(raw: RawData, tmp_path: Path) -> None:
    acc: dict[str, Any] = {}
    for method in ("finetune", "der"):
        cfg = small_cfg(method, "benchmark.epochs_per_task=6")
        acc[method] = run(cfg, raw, tmp_path / method / "events.jsonl")["acc"]
    assert acc["der"] > acc["finetune"] + 0.2


@pytest.mark.parametrize(
    "cfg",
    [
        small_cfg("progressive"),
        small_cfg("packnet"),
        small_cfg("der", TASK_IL),
        small_cfg("packnet", TASK_IL, "model.head=fixed"),
        small_cfg("er", "cl_method.replay.strategy=expandable"),
    ],
)
def test_methods_are_refused_where_they_are_not_defined(cfg: DictConfig) -> None:
    with pytest.raises(ValueError):
        check_supported(cfg)
