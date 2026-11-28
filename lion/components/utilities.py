"""Retained capabilities from lion.diagnostics.common; provenance and consumers: archive/2026-11-29/capabilities.json."""
from pathlib import Path
from omegaconf import OmegaConf
from lion.io import absolute
from lion.io import save_json
from lion.io import write_csv
from lion.io import read_csv
ROOT = Path(__file__).resolve().parents[2]

def dataset_config(cfg, name):
    data = OmegaConf.load(ROOT / 'conf' / 'data' / f'{name}.yaml')
    return OmegaConf.merge(cfg, {'data': data})
