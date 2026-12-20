from .tc_mobile import mobile
from .b08 import cfg as backbone_config

cfg = mobile(backbone_config.backbone, 256)
