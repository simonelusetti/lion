"""Retained capabilities from lion.diagnostics.data; provenance and consumers: archive/2026-11-29/capabilities.json."""
from omegaconf import OmegaConf
from lion.data import signature
from lion.components.utilities import ROOT
SHARED = ['O', 'PER', 'ORG', 'LOC']
NER = ('fewnerd', 'wikiann', 'conll2003', 'wnut')

def token_path(cfg):
    key = signature(OmegaConf.create({'data': OmegaConf.to_container(cfg.data, resolve=True), 'encoder': OmegaConf.to_container(cfg.encoder, resolve=True)}))
    return ROOT / cfg.paths.cache / 'tokens' / key
