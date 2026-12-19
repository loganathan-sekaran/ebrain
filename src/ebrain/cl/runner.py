"""Plain PyTorch training loop for the Horizon 1 protocol (docs/14-horizon-1-spec.md §3).

Implemented methods: fine-tune, joint, online EWC, SI, replay with ER, ER-ACE, DER++ or A-GEM, and
the expansion methods Progressive Nets, PackNet and DER (Yan et al. 2021).
Configs that ask for anything else raise an error instead of silently running something different.

Runs are paired by seed. Task assignment, splits, batch order, augmentation of current-task
batches and all weight initialization depend only on the seed, never on the method.
"""

import math
import time
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch.utils.flop_counter import FlopCounterMode

from ebrain.cl import metrics
from ebrain.cl.log import EventLog, provenance
from ebrain.cl.regularizers import OnlineEWC, Regularizer, SynapticIntelligence
from ebrain.cl.replay import Exemplars, ReservoirBuffer
from ebrain.cl.strategies import STRATEGIES, StepContext
from ebrain.cl.streams import (
    NORMALIZATION,
    RawData,
    Task,
    TaskStream,
    batch_indices,
    crop_flip,
    make_stream,
    normalize,
    steps_per_task,
)
from ebrain.models.expansion import ExpandableRepresentation, PackNet, ProgressiveNet
from ebrain.models.mlp import MLP
from ebrain.models.resnet import ContinualClassifier, ReducedResNet18, restrict_to_task

SCENARIOS = ("class_incremental", "task_incremental")
# Expansion methods and the one scenario each is defined for.
EXPANSION = {
    "progressive": "task_incremental",
    "packnet": "task_incremental",
    "expandable": "class_incremental",
}


def _subseed(seed: int, purpose: int) -> int:
    """Independent random streams for one run seed (purposes 100+ are per-task head inits)."""
    return (seed + 1) * 1_000_003 + purpose


BACKBONE_INIT, BATCHES, AUGMENT, REPLAY, REPLAY_AUGMENT, DROPOUT, FISHER, MEMORY = range(8)
HEAD_INIT = 100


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
    method = cfg.cl_method
    if method.replay.strategy not in STRATEGIES:
        raise ValueError(f"unknown replay strategy: {method.replay.strategy!r}")
    if method.replay.sampling not in ("reservoir", "per_task"):
        raise ValueError(f"unknown sampling: {method.replay.sampling!r}")
    if method.replay.sampling == "per_task" and method.replay.strategy == "derpp":
        raise NotImplementedError("DER++ stores logits during the task; use reservoir sampling")
    if method.ewc.solver not in ("proximal", "gradient"):
        raise ValueError(f"unknown EWC solver: {method.ewc.solver!r}")
    if method.ewc.enabled and method.si.enabled:
        raise ValueError("EWC and SI cannot be combined")
    regularized = method.ewc.enabled or method.si.enabled
    if regularized and method.replay.enabled and method.replay.strategy != "er":
        raise NotImplementedError("only plain ER can be combined with a regularizer")
    if method.architecture != "single":
        if method.architecture not in EXPANSION:
            raise ValueError(f"unknown architecture: {method.architecture!r}")
        if cfg.scenario != EXPANSION[method.architecture]:
            raise ValueError(f"{method.name} is defined for {EXPANSION[method.architecture]} only")
        if cfg.model.head != "expanding" or method.joint or regularized:
            raise ValueError(f"{method.name} needs an expanding head, and no joint or penalty")
    if (method.architecture == "expandable") != (
        method.replay.enabled and method.replay.strategy == "expandable"
    ):
        raise ValueError("the expandable architecture and replay strategy go together")
    if any(cfg.model.preallocated_blocks):
        raise NotImplementedError("preallocated_blocks needs the growth unit (TRK-13)")
    if cfg.optimizer.name != "sgd" or cfg.optimizer.schedule != "constant_per_task":
        raise NotImplementedError("only SGD with a constant learning rate is implemented")
    if cfg.benchmark.augmentation not in ("none", "crop_flip"):
        raise ValueError(f"unknown augmentation: {cfg.benchmark.augmentation!r}")
    if method.joint and (method.replay.enabled or regularized):
        raise ValueError("joint training sees every task at once; replay and penalties must be off")
    if cfg.model.name not in ("reduced_resnet18", "mlp"):
        raise ValueError(f"unknown model: {cfg.model.name!r}")
    if cfg.model.head not in ("expanding", "fixed"):
        raise ValueError(f"unknown head: {cfg.model.head!r}")


def build_backbone(cfg: DictConfig, image_shape: torch.Size) -> ReducedResNet18 | MLP:
    if cfg.name == "mlp":
        return MLP(math.prod(image_shape), cfg.width)
    return ReducedResNet18(image_shape[0], cfg.nf, cfg.stage4_width)


class Run:
    def __init__(self, cfg: DictConfig, raw: RawData) -> None:
        check_supported(cfg)
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        bench, method = cfg.benchmark, cfg.cl_method
        self.stream: TaskStream = make_stream(
            bench.name,
            raw,
            bench.num_tasks,
            bench.classes_per_task,
            bench.val_fraction,
            cfg.seed,
            bench.class_order,
        )
        self._stats = NORMALIZATION[bench.dataset] if bench.normalize else None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(_subseed(cfg.seed, BACKBONE_INIT))
            backbone = build_backbone(cfg.model, raw.train_x.shape[1:])
        self.model = self._build_model(backbone.to(self.device), raw.train_x.shape[1:])
        self.optimizer = torch.optim.SGD(
            self.model.backbone.parameters(),
            lr=cfg.optimizer.lr,
            momentum=cfg.optimizer.momentum,
            weight_decay=cfg.optimizer.weight_decay,
        )
        self.buffer: ReservoirBuffer | None = None
        if method.replay.enabled:
            self.buffer = ReservoirBuffer(
                method.replay.buffer_size,
                _subseed(cfg.seed, REPLAY),
                self.stream.num_classes if method.replay.strategy == "derpp" else None,
            )
        self.regularizer: Regularizer | None = None
        if method.ewc.enabled:
            sgd = cfg.optimizer
            proximal = method.ewc.solver == "proximal"
            self.regularizer = OnlineEWC(
                self.model,
                method.ewc["lambda"],
                method.ewc.gamma,
                self._restrict,
                step_size=sgd.lr / (1 - sgd.momentum) if proximal else None,
            )
        elif method.si.enabled:
            self.regularizer = SynapticIntelligence(self.model, method.si.c, method.si.xi)
        self._batches = torch.Generator().manual_seed(_subseed(cfg.seed, BATCHES))
        self._augment = torch.Generator().manual_seed(_subseed(cfg.seed, AUGMENT))
        self._replay_augment = torch.Generator().manual_seed(_subseed(cfg.seed, REPLAY_AUGMENT))
        self._memory = torch.Generator().manual_seed(_subseed(cfg.seed, MEMORY))
        self._fisher = torch.Generator().manual_seed(_subseed(cfg.seed, FISHER))
        self.steps = 0
        self.train_seconds = 0.0
        if cfg.model.head == "fixed":
            for task in self.stream.tasks:
                self._add_head(task.index)

    def _build_model(
        self, backbone: ReducedResNet18 | MLP, image_shape: torch.Size
    ) -> ContinualClassifier:
        cfg, bench = self.cfg, self.cfg.benchmark

        def new_backbone(seed: int) -> ReducedResNet18 | MLP:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                return build_backbone(cfg.model, image_shape)

        expansion, kind = cfg.cl_method.expansion, cfg.cl_method.architecture
        common = (backbone, bench.classes_per_task, cfg.model.head_dropout, cfg.model.name == "mlp")
        if kind == "progressive":
            return ProgressiveNet(*common, new_backbone)
        if kind == "packnet":
            return PackNet(*common, bench.num_tasks, expansion.retrain_frac)
        if kind == "expandable":
            return ExpandableRepresentation(*common, new_backbone, expansion.classifier_frac)
        return ContinualClassifier(*common)

    def _prepare(self, x: Tensor, gen: torch.Generator | None) -> Tensor:
        """To the device, normalized, and augmented if the benchmark asks for it and ``gen``."""
        if gen is not None and self.cfg.benchmark.augmentation == "crop_flip":
            x = crop_flip(x, gen)
        return normalize(x, self._stats, self.device)

    def _restrict(self, logits: Tensor, y: Tensor) -> Tensor:
        if self.cfg.scenario == "task_incremental":
            return restrict_to_task(logits, y, self.stream.classes_per_task)
        return logits

    def _add_head(self, task: int) -> None:
        params = self.model.add_head(_subseed(self.cfg.seed, HEAD_INIT + task))
        self.optimizer.add_param_group({"params": params})

    def _draw(self, below_label: int | None = None) -> Exemplars:
        assert self.buffer is not None
        old = self.buffer.sample(self.cfg.cl_method.replay.batch_size, below_label)
        logits = None if old.logits is None else old.logits.to(self.device)
        return Exemplars(self._prepare(old.x, self._replay_augment), old.y.to(self.device), logits)

    def _context(self, task: int) -> StepContext:
        replay = self.cfg.cl_method.replay
        return StepContext(
            forward=self.model,
            restrict=self._restrict,
            draw=self._draw,
            draw_earlier=lambda: self._draw(task * self.stream.classes_per_task),
            parameters=list(self.model.parameters()),
            alpha=replay.alpha,
            beta=replay.beta,
            model=self.model,
            auxiliary_weight=self.cfg.cl_method.expansion.auxiliary_weight,
        )

    def _train(self, x: Tensor, y: Tensor, max_steps: int, task: int) -> float:
        """Train on one task's data and return the mean task loss."""
        bench, replay = self.cfg.benchmark, self.cfg.cl_method.replay
        step = STRATEGIES[replay.strategy if self.buffer is not None else "er"]
        # A-GEM constrains the loss on earlier tasks, so there is nothing to replay in the first.
        first = max(replay.first_task, 2 if replay.strategy == "agem" else 1)
        context = self._context(task)
        self.model.train()
        total = torch.zeros((), device=self.device)
        start, done = time.perf_counter(), 0
        for epoch, idx in batch_indices(
            len(x), bench.batch_size, bench.epochs_per_task, self._batches
        ):
            if done == max_steps:
                break
            self.model.begin_step(done, max_steps)
            bx, by = x[idx], y[idx]
            replaying = self.buffer is not None and len(self.buffer) > 0 and task + 1 >= first
            self.optimizer.zero_grad(set_to_none=True)
            loss, logits = step(
                context, self._prepare(bx, self._augment), by.to(self.device), replaying
            )
            if self.regularizer is not None:
                self.regularizer.before_step()
            self.optimizer.step()
            self.model.after_step()
            if self.regularizer is not None:
                self.regularizer.after_step()
            if self.buffer is not None and replay.sampling == "reservoir" and epoch == 0:
                # offered once, on first presentation
                self.buffer.add(bx, by, None if logits is None else logits.cpu())
            total += loss
            done += 1
        mean_loss = float(total) / max(done, 1)
        if not math.isfinite(mean_loss):
            raise FloatingPointError("training diverged: the loss is not finite")
        self.model.end_task()
        if self.buffer is not None and replay.sampling == "per_task":
            share = self.buffer.capacity // len(self.stream.tasks)
            idx = torch.randperm(len(x), generator=self._memory)[:share]
            self.buffer.add(x[idx], y[idx])
        if self.regularizer is not None:
            self.regularizer.end_task(*self._consolidation_samples(x, y, task))
        self.steps += done
        self.train_seconds += time.perf_counter() - start
        return mean_loss

    def _consolidation_samples(self, x: Tensor, y: Tensor, task: int) -> tuple[Tensor, Tensor]:
        """Unaugmented samples for the Fisher: the current task plus replayed earlier tasks."""
        if self.buffer is not None and task > 0:
            old = self.buffer.sample(self.buffer.capacity, task * self.stream.classes_per_task)
            x, y = torch.cat([x, old.x]), torch.cat([y, old.y])
        n = self.cfg.cl_method.ewc.fisher_samples
        idx = torch.randperm(len(x), generator=self._fisher)[:n]
        return self._prepare(x[idx], None), y[idx].to(self.device)

    @torch.no_grad()
    def accuracy(self, task: Task, batch_size: int = 512) -> tuple[float, float]:
        """Test accuracy under the run's scenario, and with every other task's outputs masked."""
        self.model.eval()
        self.model.select_task(task.index)
        correct = masked = 0
        for start in range(0, len(task.test_y), batch_size):
            part = slice(start, start + batch_size)
            labels = task.test_y[part].to(self.device)
            logits = self.model(self._prepare(task.test_x[part], None))
            own = restrict_to_task(logits, labels, self.stream.classes_per_task)
            correct += int((self._restrict(logits, labels).argmax(1) == labels).sum())
            masked += int((own.argmax(1) == labels).sum())
        self.model.select_task(None)
        return correct / len(task.test_y), masked / len(task.test_y)

    def _steps_for(self, task: Task) -> int:
        bench = self.cfg.benchmark
        return steps_per_task(len(task.train_x), bench.batch_size, bench.epochs_per_task)

    def _resources(self) -> dict[str, Any]:
        self.model.eval()
        sample = self._prepare(self.stream.tasks[0].test_x[:1], None)
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            self.model(sample)
        parameters = sum(p.nbytes for p in self.model.parameters())
        exemplars = self.buffer.nbytes if self.buffer is not None else 0
        cl_state = self.model.state_nbytes
        cl_state += self.buffer.logit_nbytes if self.buffer is not None else 0
        cl_state += self.regularizer.nbytes if self.regularizer is not None else 0
        return {
            "backbone_params": self.model.backbone_params(),
            "memory_bytes": {
                "parameters": parameters,
                "cl_state": cl_state,
                "exemplars": exemplars,
                "total": parameters + cl_state + exemplars,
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
                masked: list[float] = []
                for task in tasks:
                    j = task.index
                    log.write("task_start", task=j, classes=list(task.classes), step=self.steps)
                    if self.cfg.model.head == "expanding":
                        self._add_head(j)
                    loss = self._train(task.train_x, task.train_y, self._steps_for(task), j)
                    scores = [self.accuracy(seen) for seen in tasks[: j + 1]]
                    r[j, : j + 1] = torch.tensor([own for own, _ in scores])
                    masked = [m for _, m in scores]
                    log.write(
                        "task_end",
                        task=j,
                        step=self.steps,
                        train_loss=loss,
                        accuracy=r[j, : j + 1].tolist(),
                    )
                result = {
                    **metrics.summarize(r),
                    "masked_acc": sum(masked) / len(masked),
                    "accuracy_matrix": r.tolist(),
                }
        result.update(self._resources())
        log.write("run_end", **result)
        return result

    def _joint(self, log: EventLog) -> dict[str, Any]:
        """Upper bound: all tasks at once, for as many optimizer steps as a sequential method."""
        tasks = self.stream.tasks
        if self.cfg.model.head == "expanding":
            for task in tasks:
                self._add_head(task.index)
        loss = self._train(
            torch.cat([t.train_x for t in tasks]),
            torch.cat([t.train_y for t in tasks]),
            sum(self._steps_for(t) for t in tasks),
            task=0,
        )
        scores = [self.accuracy(t) for t in tasks]
        final = [own for own, _ in scores]
        masked = [m for _, m in scores]
        log.write("task_end", task=None, step=self.steps, train_loss=loss, accuracy=final)
        # BWT, forgetting and learning accuracy need a sequence of tasks.
        return {
            "acc": sum(final) / len(final),
            "masked_acc": sum(masked) / len(masked),
            "final_accuracy": final,
        }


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
