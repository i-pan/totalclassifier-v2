from .tc_baseline import baseline

cfg = baseline(random_window=True)
cfg.acquisition = "geometry"
cfg.resize_mode = "fit"
