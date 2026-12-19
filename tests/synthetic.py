"""A small synthetic stream and config for end-to-end runs (CPU, no downloads)."""

from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from ebrain.cl.streams import RawData

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def small_cfg(method: str, *overrides: str) -> DictConfig:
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


def make_raw() -> RawData:
    """Six easy classes: a bright row at a class-specific height, plus noise."""
    gen = torch.Generator().manual_seed(0)

    def split(per_class: int) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.arange(6).repeat(per_class)
        x = torch.randint(0, 60, (len(y), 1, 12, 12), generator=gen, dtype=torch.uint8)
        for i, c in enumerate(y.tolist()):
            x[i, 0, 2 * c] = 255
        return x, y

    return RawData(*split(40), *split(10))
