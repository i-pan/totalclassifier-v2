from copy import deepcopy

from .c08 import cfg as control

cfg = deepcopy(control)
cfg.tc_control = "c08"
cfg.shuffle_slots = "single"
cfg.arbitrary_window_prob = 0.4
