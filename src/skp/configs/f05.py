from copy import deepcopy
from .f03 import cfg as control

cfg = deepcopy(control)
cfg.triplet_acquisition = False
cfg.reverse_probability = 0.5
cfg.metrics = ["tc.TripletAP"]
