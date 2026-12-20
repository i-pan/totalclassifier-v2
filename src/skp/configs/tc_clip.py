from copy import deepcopy
from .d03 import cfg as control


def experiment(context, auxiliary):
    cfg = deepcopy(control)
    cfg.tc_control = "d03"
    cfg.dataset = "tc_clips"
    cfg.model = "classification.tc_clips"
    cfg.clip_lengths = (1, 1, 1, 1, 4, 8, 16, 32)
    cfg.batch_size = 3 * len(cfg.clip_lengths)
    cfg.slice_batch_size = 3 * sum(cfg.clip_lengths)
    cfg.val_batch_size = 1
    cfg.core_size = 128
    cfg.with_context = context
    cfg.aux_masks = auxiliary
    cfg.aux_weight = 0.25 if auxiliary else 0.0
    cfg.aux_pos_weight = 10.0
    cfg.context_weight = 0.5 if context else 0.0
    cfg.metrics = ["tc.ClipAP"]
    return cfg


def mixed_sampling(parent):
    """Opt in to paired independent and contiguous coverage streams on one GPU."""
    cfg = deepcopy(parent)
    cfg.dataset = "tc_mixed"
    cfg.sampler = "CoverageSampler"
    cfg.clip_lengths = (8, 16, 32)
    cfg.batch_size = 3
    cfg.slice_batch_size = 192
    return cfg
