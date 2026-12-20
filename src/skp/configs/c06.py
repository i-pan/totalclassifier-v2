from copy import deepcopy

from .b01 import cfg as control

cfg = deepcopy(control)
cfg.tc_control = "b01"
cfg.num_input_channels = 4
