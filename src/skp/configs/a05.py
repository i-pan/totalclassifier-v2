from .tc_baseline import baseline

cfg = baseline(random_window=True)
cfg.acquisition = "resolution"
cfg.resize_mode = "fit"
