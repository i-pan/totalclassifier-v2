"""ConvNeXt Atto 256 with I07 distillation and auxiliary segmentation."""

from .tc_mobile import mobile
from .j02 import cfg as control

cfg = mobile(control.backbone, 256)
cfg.tc_control = "j02"
cfg.tc_backbone_args = {}
