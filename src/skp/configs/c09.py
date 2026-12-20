from copy import deepcopy

from .a03 import cfg as control

cfg = deepcopy(control)
cfg.tc_control = "a03"
cfg.pool = "avgmax"
