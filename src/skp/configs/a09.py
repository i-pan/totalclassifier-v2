from .tc_baseline import baseline

cfg = baseline(random_window=True)
cfg.seed = 137
cfg.acquisition = "none"
cfg.resize_mode = "stretch"
