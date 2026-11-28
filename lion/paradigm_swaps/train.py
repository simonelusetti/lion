"""Fixed-regime inputs; student fitting is shared with other experiments."""
from lion.components import frozen_data as source
from .generate import root,load


def train(cfg,out):
    from ..pools import fit_readouts
    raw=load(root(cfg)/'prepare/raw.pt');bank=source.load(cfg)
    full=load(source.paths(cfg)/'scorer/full_features.pt')
    validation=source.readout_data(bank['sets']['validation'],full['validation'],'ner')
    arms=list(cfg.paradigm_swaps.arms)
    augmented=[load(root(cfg)/'generate'/a/'accepted_features_draw0.pt') for a in arms]
    return fit_readouts(raw, augmented, validation, cfg, out, arms,
                        len(bank['labels']['ner']), cfg.augmentation.seeds)
