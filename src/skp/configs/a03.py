from .tc_baseline import baseline

cfg = baseline(random_window=True)
cfg.acquisition = "none"
cfg.resize_mode = "stretch"
