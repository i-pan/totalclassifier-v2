from .tc_baseline import baseline

cfg = baseline(random_window=True)
cfg.acquisition = "none"
cfg.resize_mode = "stretch"
cfg.backbone = "convnext_zepto_rms.ra4_e3600_r224_in1k"
cfg.tc_backbone_args = {}
