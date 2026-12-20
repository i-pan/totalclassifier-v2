from .tc_baseline import baseline

cfg = baseline(random_window=True)
cfg.acquisition = "none"
cfg.resize_mode = "stretch"
cfg.backbone = "mobilenetv4_conv_small.e3600_r256_in1k"
cfg.tc_backbone_args = {}
