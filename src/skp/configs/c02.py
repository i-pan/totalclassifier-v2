from copy import deepcopy

from .b01 import cfg as control

cfg = deepcopy(control)
cfg.tc_control = "b01"
cfg.image_height = cfg.image_width = 192
