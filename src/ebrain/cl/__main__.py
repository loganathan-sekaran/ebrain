"""Run one experiment: ``python -m ebrain.cl benchmark=split_mnist cl_method=er growth=none``."""

import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from ebrain.cl.runner import check_supported, run
from ebrain.cl.streams import load_raw

# The config tree lives in the repository, so run from an editable install of a checkout.
CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"


@hydra.main(version_base="1.3", config_path=str(CONFIG_DIR), config_name="config")
def main(cfg: DictConfig) -> None:
    check_supported(cfg)  # before any download
    raw = load_raw(cfg.benchmark.dataset, Path(cfg.data_dir))
    out = Path(HydraConfig.get().runtime.output_dir) / "events.jsonl"
    result = run(cfg, raw, out)
    summary = {k: round(result[k], 4) for k in ("acc", "bwt", "forgetting") if k in result}
    logging.getLogger("ebrain").info("%s -> %s", summary, out)


if __name__ == "__main__":
    main()
