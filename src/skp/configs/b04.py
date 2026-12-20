from .tc_baseline import baseline

cfg = baseline(random_window=True)
cfg.acquisition = "none"
cfg.resize_mode = "stretch"
cfg.backbone = "efficientvit_m3.r224_in1k"
cfg.tc_backbone_args = {"img_size": 256}
