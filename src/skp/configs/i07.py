from .tc_auxiliary import auxiliary
from .i05 import cfg as control

cfg = auxiliary(stack=True)
cfg.tc_control = "i05"
cfg.backbone = control.backbone
cfg.image_height = cfg.image_width = control.image_height
cfg.num_epochs = control.num_epochs
cfg.scheduler_params["warmup_steps"] = control.scheduler_params["warmup_steps"]

# Limit simultaneous 192-center batches buffered in host RAM.
cfg.num_workers = 4
