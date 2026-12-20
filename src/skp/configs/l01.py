"""ConvNeXt Atto with the K-series mask and distillation objectives."""

from .tc_mobile import mobile
from .j02 import cfg as atto

cfg = mobile(atto.backbone, 192)
cfg.tc_control = "j02"
cfg.tc_backbone_args = {}
