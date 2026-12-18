"""Plain PyTorch training loop for the Horizon 1 protocol (docs/14-horizon-1-spec.md §3).

Implemented methods: fine-tune, joint and experience replay (ER). Configs that ask for anything
else raise ``NotImplementedError`` instead of silently running a different method.

Runs are paired by seed. Task assignment, splits, batch order, augmentation of current-task
batches and all weight initialization depend only on the seed, never on the method.
"""

import math
import time
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn
from torch.utils.flop_counter import FlopCounterMode

from ebrain.cl import metrics
from ebrain.cl.log import EventLog, provenance
from ebrain.cl.replay import ReservoirBuffer
from ebrain.cl.streams import (
    RawData,
    Task,
    TaskStream,
    batch_indices,
    crop_flip,
    make_stream,
    normalize,
    steps_per_task,
)
from ebrain.models.resnet import ContinualClassifier, ReducedResNet18, restrict_to_task

SCENARIOS = ("class_incremental", "task_incremental")


def _subseed(seed: int, purpose: int) -> int:
    """Independent random streams for one run seed (purposes 100+ are per-task head inits)."""
    return (seed + 1) * 1_000_003 + purpose


BACKBONE_INIT, BATCHES, AUGMENT, REPLAY, REPLAY_AUGMENT, DROPOUT, HEAD_INIT = 0, 1, 2, 3, 4, 5, 100


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def check_supported(cfg: DictConfig) -> None:
    if cfg.scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}, got {cfg.scenario!r}")
    if cfg.growth.enabled:
        raise NotImplementedError("growth is not implemented yet (TRK-13); use growth=none")
    if cfg.cl_method.ewc.enabled:
        raise NotImplementedError("online EWC is not implemented yet; use cl_method=er or finetune")
    if any(cfg.model.preallocated_blocks):
        raise NotImplementedError("preallocated_blocks needs the growth unit (TRK-13)")
    if cfg.optimizer.name != "sgd" or cfg.optimizer.schedule != "constant_per_task":
        raise NotImplementedError("only SGD with a constant learning rate is implemented")
    if cfg.benchmark.augmentation not in ("none", "crop_flip"):
        raise ValueError(f"unknown augmentation: {cfg.benchmark.augmentation!r}")
    if cfg.cl_method.joint and cfg.cl_method.replay.enabled:
        raise ValueError("joint training sees every task at once; replay must be off")


class Run:
    def __init__(self, cfg: DictConfig, raw: RawData) -> None:
        check_supported(cfg)
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        bench = cfg.benchmark
        self.stream: TaskStream = make_stream(
            bench.name, raw, bench.num_tasks, bench.classes_per_task, bench.val_fraction, cfg.seed
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(_subseed(cfg.seed, BACKBONE_INIT))
            backbone = ReducedResNet18(raw.train_x.shape[1], cfg.model.nf, cfg.model.stage4_width)
        self.model = ContinualClassifier(
            backbone.to(self.device), bench.classes_per_task, cfg.model.head_dropout
        )
        self.optimizer = torch.optim.SGD(
            self.model.backbone.parameters(),
            lr=cfg.optimizer.lr,
            momentum=cfg.optimizer.momentum,
            weight_decay=cfg.optimizer.weight_decay,
        )
        self.buffer = (
            ReservoirBuffer(cfg.cl_method.replay.buffer_size, _subseed(cfg.seed, REPLAY))
            if cfg.cl_method.replay.enabled
            else None
        )
        self._batches = torch.Generator().manual_seed(_subseed(cfg.seed, BATCHES))
        self._augment = torch.Generator().manual_seed(_subseed(cfg.seed, AUGMENT))
        self._replay_augment = torch.Generator().manual_seed(_subseed(cfg.seed, REPLAY_AUGMENT))
        self.steps = 0
        self.train_seconds = 0.0

    def _prepare(self, x: Tensor, gen: torch.Generator) -> Tensor:
        if self.cfg.benchmark.augmentation == "crop_flip":
            x = crop_flip(x, gen)
        return normalize(x, self.stream.name, self.device)

    def _logits(self, x: Tensor, y: Tensor) -> Tensor:
        logits: Tensor = self.model(x)
        if self.cfg.scenario == "task_incremental":
            logits = restrict_to_task(logits, y, self.stream.classes_per_task)
        return logits

    def _add_head(self, task: int) -> None:
        params = self.model.add_head(_subseed(self.cfg.seed, HEAD_INIT + task))
        self.optimizer.add_param_group({"params": params})

    def _train(self, x: Tensor, y: Tensor, max_steps: int, replay: bool) -> float:
        """Train on one task's data and return the mean loss. ``replay``: draw from the buffer."""
        bench = self.cfg.benchmark
        self.model.train()
        total = torch.zeros((), device=self.device)
        start, done = time.perf_counter(), 0
        for epoch, idx in batch_indices(
            len(x), bench.batch_size, bench.epochs_per_task, self._batches
        ):
            if done == max_steps:
                break
            bx, by = x[idx], y[idx]
            inputs, labels = self._prepare(bx, self._augment), by
            if replay and self.buffer is not None:
                rx, ry = self.buffer.sample(self.cfg.cl_method.replay.batch_size)
                inputs = torch.cat([inputs, self._prepare(rx, self._replay_augment)])
                labels = torch.cat([labels, ry])
            labels = labels.to(self.device)
            loss = nn.functional.cross_entropy(self._logits(inputs, labels), labels)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            self.optimizer.step()
            if self.buffer is not None and epoch == 0:
                self.buffer.add(bx, by)  # offered once, on first presentation
            total += loss.detach()
            done += 1
        mean_loss = float(total) / max(done, 1)
        if not math.isfinite(mean_loss):
            raise FloatingPointError("training diverged: the loss is not finite")
        self.steps += done
        self.train_seconds += time.perf_counter() - start
        return mean_loss

    @torch.no_grad()
    def accuracy(self, task: Task, batch_size: int = 512) -> float:
        self.model.eval()
        correct = 0
        for start in range(0, len(task.test_y), batch_size):
            part = slice(start, start + batch_size)
            labels = task.test_y[part].to(self.device)
            x = normalize(task.test_x[part], self.stream.name, self.device)
            pred = self._logits(x, labels).argmax(1)
            correct += int((pred == labels).sum())
        return correct / len(task.test_y)

    def _steps_for(self, task: Task) -> int:
        bench = self.cfg.benchmark
        return steps_per_task(len(task.train_x), bench.batch_size, bench.epochs_per_task)

    def _resources(self) -> dict[str, Any]:
        self.model.eval()
        sample = normalize(self.stream.tasks[0].test_x[:1], self.stream.name, self.device)
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            self.model(sample)
        parameters = sum(p.nbytes for p in self.model.parameters())
        exemplars = self.buffer.nbytes if self.buffer is not None else 0
        return {
            "backbone_params": self.model.backbone_params(),
            "memory_bytes": {
                "parameters": parameters,
                "cl_state": 0,
                "exemplars": exemplars,
                "total": parameters + exemplars,
            },
            "inference_flops": counter.get_total_flops(),
            "steps": self.steps,
            "train_seconds": round(self.train_seconds, 2),
        }

    def execute(self, log: EventLog) -> dict[str, Any]:
        tasks = self.stream.tasks
        with torch.random.fork_rng():
            torch.manual_seed(_subseed(self.cfg.seed, DROPOUT))
            if self.cfg.cl_method.joint:
                result = self._joint(log)
            else:
                r = torch.full((len(tasks), len(tasks)), math.nan, dtype=torch.float64)
                for task in tasks:
                    j = task.index
                    log.write("task_start", task=j, classes=list(task.classes), step=self.steps)
                    self._add_head(j)
                    loss = self._train(
                        task.train_x, task.train_y, self._steps_for(task), replay=j > 0
                    )
                    for seen in tasks[: j + 1]:
                        r[j, seen.index] = self.accuracy(seen)
                    log.write(
                        "task_end",
                        task=j,
                        step=self.steps,
                        train_loss=loss,
                        accuracy=r[j, : j + 1].tolist(),
                    )
                result = {**metrics.summarize(r), "accuracy_matrix": r.tolist()}
        result.update(self._resources())
        log.write("run_end", **result)
        return result

    def _joint(self, log: EventLog) -> dict[str, Any]:
        """Upper bound: all tasks at once, for as many optimizer steps as a sequential method."""
        tasks = self.stream.tasks
        for task in tasks:
            self._add_head(task.index)
        loss = self._train(
            torch.cat([t.train_x for t in tasks]),
            torch.cat([t.train_y for t in tasks]),
            sum(self._steps_for(t) for t in tasks),
            replay=False,
        )
        final = [self.accuracy(t) for t in tasks]
        log.write("task_end", task=None, step=self.steps, train_loss=loss, accuracy=final)
        # BWT, forgetting and learning accuracy need a sequence of tasks.
        return {"acc": sum(final) / len(final), "final_accuracy": final}


def run(cfg: DictConfig, raw: RawData, log_path: Path) -> dict[str, Any]:
    experiment = Run(cfg, raw)
    with EventLog(log_path) as log:
        log.write(
            "run_start",
            config=OmegaConf.to_container(cfg, resolve=True),
            data_sha256=raw.sha256(),
            **provenance(experiment.device),
        )
        return experiment.execute(log)
