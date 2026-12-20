from copy import deepcopy

from .b07 import cfg as control

cfg = deepcopy(control)
cfg.tc_control = "b07"
cfg.image_height = cfg.image_width = 192
