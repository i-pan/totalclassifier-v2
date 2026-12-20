from copy import deepcopy
from .f01 import cfg as f01
from .d03 import cfg as d03


def auxiliary(stack):
    cfg = deepcopy(f01 if stack else d03)
    cfg.tc_control = "f01" if stack else "d03"
    cfg.dataset = "tc_auxiliary"
    cfg.model = "classification.tc_auxiliary"
    cfg.neighbor_dropout = 0.25 if stack else 1.0
    cfg.stack_neighbors = stack
    cfg.with_context = stack  # ClipAP's additional single-slice evaluation
    cfg.context_weight = 0.0
    cfg.aux_masks = True
    cfg.aux_pos_weight = 10.0
    cfg.aux_weight = 0.25
    return cfg
