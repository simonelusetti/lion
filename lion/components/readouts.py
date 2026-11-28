"""Retained capabilities from lion.partition.train; provenance and consumers: archive/2026-11-29/capabilities.json."""
from pathlib import Path
import torch
from omegaconf import OmegaConf
from tagger.ensemble import IndependentReadouts
from lion.eval import metric_vectors
from lion.pools import predict_readouts as predict

def load_model(path, cfg):
    saved = torch.load(Path(path) / 'model.pt', map_location='cpu', weights_only=False)
    tagger = OmegaConf.create({'name': 'linear'}) if saved['linear'] else cfg.tagger
    model = IndependentReadouts(tagger, saved['dimension'], saved['labels'], saved['heads'])
    model.load_state_dict(saved['state'])
    return model.to(cfg.runtime.device).eval()
