"""Aggregate event logs into mean and 95% CI per method: ``python -m ebrain.cl.report DIR``."""

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from ebrain.cl.log import read_events
from ebrain.cl.metrics import mean_ci

METRICS = ("acc", "bwt", "forgetting", "learning_accuracy", "masked_acc")


def load_runs(root: Path) -> list[dict[str, Any]]:
    """One record per completed run. Unfinished or failed runs are an error, not a silent gap."""
    runs = []
    for path in sorted(root.rglob("events.jsonl")):
        events = list(read_events(path))
        if not events or events[-1]["event"] != "run_end":
            raise ValueError(f"{path} has no run_end event: the run failed or is still going")
        runs.append({"path": path, "config": events[0]["config"], "result": events[-1]})
    if not runs:
        raise ValueError(f"no events.jsonl under {root}")
    return runs


def table(runs: list[dict[str, Any]]) -> str:
    """Markdown table in percent. Runs group by everything in the config except the seed."""
    groups: dict[tuple[str, str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    settings: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in runs:
        cfg = r["config"]
        key = (cfg["benchmark"]["name"], cfg["scenario"], cfg["cl_method"]["name"])
        rest = {k: v for k, v in cfg.items() if k not in ("seed", "log_dir", "data_dir")}
        if settings.setdefault(key, rest) != rest:
            raise ValueError(f"{key}: runs with different settings cannot share a row")
        if cfg["seed"] in groups[key]:
            raise ValueError(f"{key}: seed {cfg['seed']} appears twice")
        groups[key][cfg["seed"]] = r["result"]

    lines = [
        "| Benchmark | Scenario | Method | Seeds | " + " | ".join(METRICS) + " |",
        "|---" * (4 + len(METRICS)) + "|",
    ]
    for key, by_seed in sorted(groups.items()):
        cells = []
        for metric in METRICS:
            values = [res[metric] for res in by_seed.values() if res.get(metric) is not None]
            if len(values) != len(by_seed):
                cells.append("n/a")
            elif len(values) == 1:
                cells.append(f"{100 * values[0]:.1f}")
            else:
                ci = mean_ci(values)
                cells.append(f"{100 * ci.mean:.1f} ± {100 * (ci.high - ci.mean):.1f}")
        lines.append("| " + " | ".join([*key, str(len(by_seed)), *cells]) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m ebrain.cl.report DIR")
    print(table(load_runs(Path(sys.argv[1]))))
