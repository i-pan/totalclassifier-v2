from copy import deepcopy
from .d03 import cfg as control

cfg = deepcopy(control)
cfg.tc_control = "d03"
cfg.dataset = "tc_triplet"
cfg.model = "classification.tc_triplet"
cfg.stem_mode = "spatial_depth"
cfg.neighbor_dropout = 0.25
cfg.with_context = True
cfg.metrics = ["tc.ClipAP"]
cfg.val_batch_size = 128
