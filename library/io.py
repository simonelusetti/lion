"""Artifact I/O and path helpers shared across research modules."""
import csv
import json
import os
from pathlib import Path

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def absolute(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def dataset_config(cfg, name):
    data = OmegaConf.load(ROOT / "conf" / "data" / f"{name}.yaml")
    return OmegaConf.merge(cfg, {"data": data})


def load_pt(path):
    return torch.load(path, mmap=True, weights_only=False)


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def save_json(path, value, *, allow_nan=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=allow_nan, default=str) + "\n")


def load_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)
