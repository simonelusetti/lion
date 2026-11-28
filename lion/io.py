"""Small artifact I/O helpers shared by research scripts."""
import csv
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]


def absolute(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_pt(path):
    return torch.load(path, mmap=True, weights_only=False)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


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
