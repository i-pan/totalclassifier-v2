from copy import deepcopy

from .a03 import cfg as control

cfg = deepcopy(control)
cfg.tc_control = "a03"
cfg.image_height = cfg.image_width = 192
