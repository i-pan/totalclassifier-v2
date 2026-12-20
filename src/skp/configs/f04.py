from copy import deepcopy
from .f03 import cfg as control

cfg = deepcopy(control)
cfg.triplet_acquisition = True
cfg.reverse_probability = 0.0
cfg.metrics = ["tc.TripletAP"]
