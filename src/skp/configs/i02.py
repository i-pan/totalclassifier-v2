from copy import deepcopy
from .f03 import cfg as control

cfg = deepcopy(control)
cfg.tc_control = "f03"
cfg.backbone = "convnext_tiny.fb_in1k"
