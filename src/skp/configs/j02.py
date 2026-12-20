"""Atto 256 with the same supervision as J01."""

from copy import deepcopy
from .j01 import cfg as control

cfg = deepcopy(control)
cfg.tc_control = "j01"
cfg.backbone = "convnext_atto.d2_in1k"
