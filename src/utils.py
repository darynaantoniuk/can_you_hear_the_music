from __future__ import annotations

import logging
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | None = None) -> dict:
    """Read config.yaml."""
    path = path or ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_path(cfg: dict, key: str) -> Path:
    """Absolute path for a key in the config paths."""
    p = ROOT / cfg["paths"][key]
    if key != "raw":
        p.mkdir(parents=True, exist_ok=True)
    return p


def setup_logging(name: str, cfg: dict) -> logging.Logger:
    """Logger that writes to the console and to a log file."""
    log_dir = get_path(cfg, "logs")
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(log_dir / f"{name}.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def region_indices(cfg: dict, region: str) -> list[int]:
    """Channel indices of a region."""
    chans = cfg["channels"]
    if region == "all":
        return list(range(len(chans)))
    return [chans.index(c) for c in cfg["regions"][region]]
