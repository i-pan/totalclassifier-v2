from copy import deepcopy
from .i03 import cfg as control

cfg = deepcopy(control)
cfg.tc_control = "i03"
cfg.image_height = cfg.image_width = 384

# Limit simultaneous 192-center batches buffered in host RAM.
cfg.num_workers = 4
