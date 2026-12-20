from copy import deepcopy

from .b03 import cfg as control

cfg = deepcopy(control)
cfg.tc_control = "b03"
cfg.image_height = cfg.image_width = 192
