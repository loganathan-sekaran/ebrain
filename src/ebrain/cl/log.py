"""One JSONL event log per run (docs/14-horizon-1-spec.md §5). The file is the record."""

import json
import math
import platform
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import torch


class EventLog:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # "x": a run never overwrites or appends to another run's record.
        self._file = path.open("x", encoding="utf-8")
        self._start = time.perf_counter()

    def write(self, event: str, **fields: Any) -> None:
        record = {"event": event, "t": round(time.perf_counter() - self._start, 3), **fields}
        # NaN is not valid JSON, so undefined metrics are stored as null.
        self._file.write(json.dumps(_nan_to_none(record), allow_nan=False) + "\n")
        self._file.flush()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc is not None:
            self.write("run_failed", error=f"{type(exc).__name__}: {exc}")
        self._file.close()


def _nan_to_none(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _nan_to_none(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_nan_to_none(v) for v in value]
    return value


def read_events(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).parent), *args],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def provenance(device: torch.device) -> dict[str, Any]:
    """What is needed to rerun: commit, dirty flag, library versions and hardware."""
    status = _git("status", "--porcelain")
    return {
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.machine(),
    }
