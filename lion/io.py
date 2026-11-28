"""Minimal I/O, hashing, and Forge/Hydra stage orchestration."""
import csv
import json
import sys
import time
from hashlib import sha1
from pathlib import Path

import torch
from forge import run, start_run
from omegaconf import OmegaConf

from .runtime import configure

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


def signature(value):
    return sha1(OmegaConf.to_yaml(value, resolve=True, sort_keys=True).encode()).hexdigest()[:12]


def make_main(handlers, root_fn, hooks=None):
    """Build a Forge/Hydra entry point dispatching `cfg.stage.experiment`."""
    def main(cfg):
        OmegaConf.resolve(cfg)
        configure(cfg)
        cfg.forge.store = str(absolute(cfg.forge.store))
        tracking = start_run(cfg)
        root = root_fn(cfg)
        root.mkdir(parents=True, exist_ok=True)
        stage = cfg.stage.experiment
        out = root / stage
        out.mkdir(exist_ok=True)
        OmegaConf.save(cfg, root / "config.yaml")
        OmegaConf.save(cfg, out / "config.yaml")
        if not (root / "timing.json").exists():
            save_json(root / "timing.json", {"started_unix": time.time()})
        started = time.monotonic()
        print(f"{root.name}/{stage} ({cfg.runtime.device})", flush=True)
        result = handlers[stage](cfg, out)
        save_json(out / "runtime.json", {"seconds": time.monotonic() - started})
        if hooks and stage in hooks:
            hooks[stage](cfg, root, out)
        tracking.finish(result)
        return 0

    return main


def launch(module, cfg_name, stages, argv=None):
    args = sys.argv[1:] if argv is None else argv
    selected = [None] if any(a.startswith("stage.experiment=") for a in args) else list(stages)
    for stage in selected:
        extra = [] if stage is None else [f"stage.experiment={stage}"]
        package, main_module = module.rsplit(".", 1)
        status = run(package, args + extra, main_module=main_module,
                     config_dir=str(ROOT / "conf"), config_name=cfg_name)
        if status:
            sys.exit(status)
