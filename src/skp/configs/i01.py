from copy import deepcopy
from .f03 import cfg as control

cfg = deepcopy(control)
cfg.tc_control = "f03"
cfg.image_height = cfg.image_width = 320
