from .tc_baseline import baseline

cfg = baseline(random_window=True)
cfg.acquisition = "none"
cfg.resize_mode = "stretch"
cfg.backbone = "mobilenetv3_large_100.ra_in1k"
cfg.tc_backbone_args = {}
