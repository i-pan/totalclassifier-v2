"""F01 with a proportionally shortened warmup and cosine schedule."""

from copy import deepcopy
from .f01 import cfg as control

cfg = deepcopy(control)
cfg.num_epochs = 10
cfg.scheduler_params["warmup_steps"] = 1000
