"""End-to-end runs of the harness on a small synthetic stream (CPU, no downloads)."""

import math
from pathlib import Path
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from ebrain.cl.log import read_events
from ebrain.cl.report import load_runs, table
from ebrain.cl.runner import Run, check_supported, run
from ebrain.cl.streams import RawData
from ebrain.models.resnet import ContinualClassifier, ReducedResNet18, restrict_to_task

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _cfg(method: str, *overrides: str) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(
            config_name="config",
            overrides=[
                "benchmark=split_mnist",
                "growth=none",
                f"cl_method={method}",
                "device=cpu",
                "benchmark.num_tasks=3",
                "benchmark.batch_size=8",
                "benchmark.replay_buffer_size=30",
                "model.nf=4",
                *overrides,
            ],
        )


@pytest.fixture(scope="module")
def raw() -> RawData:
    """Six easy classes: a bright row at a class-specific height, plus noise."""
    gen = torch.Generator().manual_seed(0)

    def split(per_class: int) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.arange(6).repeat(per_class)
        x = torch.randint(0, 60, (len(y), 1, 12, 12), generator=gen, dtype=torch.uint8)
        for i, c in enumerate(y.tolist()):
            x[i, 0, 2 * c] = 255
        return x, y

    return RawData(*split(40), *split(10))


def _run(cfg: DictConfig, raw: RawData, path: Path) -> dict[str, Any]:
    return run(cfg, raw, path / "events.jsonl")


def test_backbone_matches_the_spec_size() -> None:
    model = ContinualClassifier(ReducedResNet18(3), classes_per_task=10, dropout=0.1)
    assert model.backbone_params() == 1_093_140
    model.add_head(0)
    assert model.backbone_params() == 1_093_140  # the head never counts toward the growth budget


def test_adding_a_head_keeps_earlier_logits_and_names() -> None:
    model = ContinualClassifier(ReducedResNet18(1, nf=4), classes_per_task=2, dropout=0.1).eval()
    model.add_head(0)
    x = torch.randn(3, 1, 12, 12)
    before, names = model(x), {n for n, _ in model.named_parameters()}
    model.add_head(1)
    after = model(x)
    assert after.shape == (3, 4)
    assert torch.equal(after[:, :2], before)
    assert names < {n for n, _ in model.named_parameters()}


def test_restrict_to_task_leaves_only_the_samples_own_classes() -> None:
    masked = restrict_to_task(torch.zeros(2, 6), torch.tensor([1, 4]), classes_per_task=2)
    assert masked[0].isfinite().tolist() == [True, True, False, False, False, False]
    assert masked[1].isfinite().tolist() == [False, False, False, False, True, True]


@pytest.mark.parametrize("scenario", ["class_incremental", "task_incremental"])
@pytest.mark.parametrize("method", ["finetune", "er_ace", "derpp", "agem", "si", "ewc_replay"])
def test_same_seed_gives_the_same_metrics(
    method: str, scenario: str, raw: RawData, tmp_path: Path
) -> None:
    cfg = _cfg(method, f"scenario={scenario}")
    a, b = _run(cfg, raw, tmp_path / "a"), _run(cfg, raw, tmp_path / "b")
    assert torch.equal(
        torch.tensor(a["accuracy_matrix"]).nan_to_num(-1),
        torch.tensor(b["accuracy_matrix"]).nan_to_num(-1),
    )


def test_methods_are_paired_by_seed(raw: RawData) -> None:
    """Task 1 has no replay, so fine-tune and ER must be bit-identical after it, and so must the
    next task's new head."""
    runs = [Run(_cfg(m), raw) for m in ("finetune", "er")]
    states = []
    for r in runs:
        task = r.stream.tasks[0]
        with torch.random.fork_rng():
            torch.manual_seed(0)
            r._add_head(0)
            r._train(task.train_x, task.train_y, r._steps_for(task), task=0)
            torch.rand(1 + len(states))  # later heads must not depend on the global RNG state
            r._add_head(1)
        states.append(r.model.state_dict())
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])


def test_every_method_takes_the_same_number_of_steps(raw: RawData, tmp_path: Path) -> None:
    # 80 images per task, 90% for training, batches of 8, 1 epoch, 3 tasks
    for method in ("finetune", "er", "joint", "ewc", "si", "derpp", "agem", "er_ace"):
        assert _run(_cfg(method), raw, tmp_path / method)["steps"] == 3 * 9


def test_the_buffer_is_offered_each_sample_once(raw: RawData) -> None:
    r = Run(_cfg("er", "benchmark.epochs_per_task=3"), raw)
    task = r.stream.tasks[0]
    r._add_head(0)
    r._train(task.train_x, task.train_y, r._steps_for(task), task=0)
    assert r.buffer is not None
    assert r.buffer.offered == 72


def test_er_memory_counts_the_exemplars(raw: RawData, tmp_path: Path) -> None:
    er = _run(_cfg("er"), raw, tmp_path / "er")["memory_bytes"]
    ft = _run(_cfg("finetune"), raw, tmp_path / "ft")["memory_bytes"]
    assert er["exemplars"] == 30 * (12 * 12 + 8)
    assert er["total"] - ft["total"] == er["exemplars"]


def test_per_task_sampling_gives_every_task_an_equal_share(raw: RawData) -> None:
    cfg = _cfg("agem", "cl_method.replay.sampling=per_task", "cl_method.replay.batch_size=8")
    r = Run(cfg, raw)
    for task in r.stream.tasks:
        r._add_head(task.index)
        r._train(task.train_x, task.train_y, r._steps_for(task), task=task.index)
    assert r.buffer is not None
    assert (r.buffer.labels // 2).bincount().tolist() == [10, 10, 10]


def test_memory_counts_stored_logits_and_penalty_state(raw: RawData, tmp_path: Path) -> None:
    memory = {m: _run(_cfg(m), raw, tmp_path / m)["memory_bytes"] for m in ("derpp", "ewc", "si")}
    assert memory["derpp"]["cl_state"] == 30 * 6 * 4  # float32 logits for all six classes
    parameters = memory["ewc"]["parameters"]
    assert memory["ewc"]["cl_state"] == 2 * parameters  # importance and anchor
    assert memory["si"]["cl_state"] == 3 * parameters  # plus the running path integral


def test_learns_easy_classes_when_trained_jointly(raw: RawData, tmp_path: Path) -> None:
    cfg = _cfg("joint", "benchmark.epochs_per_task=10", "optimizer.lr=0.1")
    assert _run(cfg, raw, tmp_path)["acc"] > 0.9


def test_task_incremental_scores_each_task_on_its_own_classes(raw: RawData) -> None:
    """A huge bias on the last head captures every class-incremental prediction, but must not
    touch the task-incremental score of an earlier task."""
    scores = {}
    for scenario in ("class_incremental", "task_incremental"):
        r = Run(_cfg("finetune", f"scenario={scenario}", "benchmark.epochs_per_task=5"), raw)
        task = r.stream.tasks[0]
        r._add_head(0)
        r._train(task.train_x, task.train_y, r._steps_for(task), task=0)
        before = r.accuracy(task)[0]
        r._add_head(1)
        last = r.model.heads[1]
        assert isinstance(last, torch.nn.Linear)
        torch.nn.init.constant_(last.bias, 1e4)
        scores[scenario] = (before, r.accuracy(task)[0])
    assert scores["class_incremental"][0] > 0.5
    assert scores["class_incremental"][1] == 0.0
    assert scores["task_incremental"][0] == scores["task_incremental"][1]


def test_cifar_shaped_data_runs_with_augmentation(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(0)
    y = torch.arange(6).repeat(20)
    x = torch.randint(0, 256, (120, 3, 32, 32), generator=gen, dtype=torch.uint8)
    cfg = _cfg("er", "benchmark=split_cifar100", "benchmark.classes_per_task=2")
    assert cfg.benchmark.augmentation == "crop_flip"
    result = _run(cfg, RawData(x, y, x[:30], y[:30]), tmp_path)
    # 40 images per task, 90% for training, batches of 8, 5 epochs, 3 tasks
    assert result["steps"] == 3 * 4 * 5


def test_event_log_records_the_run(raw: RawData, tmp_path: Path) -> None:
    result = _run(_cfg("er", "seed=4"), raw, tmp_path)
    events = list(read_events(tmp_path / "events.jsonl"))
    assert [e["event"] for e in events] == [
        "run_start",
        *["task_start", "task_end"] * 3,
        "run_end",
    ]
    start, end = events[0], events[-1]
    assert start["config"]["seed"] == 4
    assert start["data_sha256"] == raw.sha256()
    assert {"git_sha", "git_dirty", "torch", "device"} <= start.keys()
    assert end["acc"] == pytest.approx(result["acc"])
    assert end["accuracy_matrix"][0][1] is None  # not evaluated, and valid JSON


def test_a_log_is_never_overwritten(raw: RawData, tmp_path: Path) -> None:
    _run(_cfg("finetune"), raw, tmp_path)
    with pytest.raises(FileExistsError):
        _run(_cfg("finetune"), raw, tmp_path)


def test_divergence_fails_the_run_and_the_report(raw: RawData, tmp_path: Path) -> None:
    with pytest.raises(FloatingPointError):
        _run(_cfg("finetune", "optimizer.lr=1e30"), raw, tmp_path)
    assert list(read_events(tmp_path / "events.jsonl"))[-1]["event"] == "run_failed"
    with pytest.raises(ValueError, match="no run_end"):
        load_runs(tmp_path)


@pytest.mark.parametrize(
    "overrides",
    [
        ["growth=plateau_pressure"],
        ["cl_method=derpp", "cl_method.ewc.enabled=true"],
        ["model.preallocated_blocks=[0,0,0,1]"],
    ],
)
def test_unimplemented_configs_are_refused(overrides: list[str]) -> None:
    with pytest.raises(NotImplementedError):
        check_supported(_cfg("finetune", *overrides))


def test_report_aggregates_over_seeds(raw: RawData, tmp_path: Path) -> None:
    accs = [_run(_cfg("finetune", f"seed={s}"), raw, tmp_path / str(s))["acc"] for s in range(3)]
    _run(_cfg("joint"), raw, tmp_path / "joint")
    text = table(load_runs(tmp_path))
    row = next(line for line in text.splitlines() if "finetune" in line)
    assert f"| 3 | {100 * math.fsum(accs) / 3:.1f} ±" in row
    assert "n/a" in next(line for line in text.splitlines() if "joint" in line)


def test_report_refuses_to_mix_settings(raw: RawData, tmp_path: Path) -> None:
    _run(_cfg("finetune", "seed=0"), raw, tmp_path / "0")
    _run(_cfg("finetune", "seed=1", "optimizer.lr=0.1"), raw, tmp_path / "1")
    with pytest.raises(ValueError, match="different settings"):
        table(load_runs(tmp_path))
