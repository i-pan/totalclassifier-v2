from .tc_sequence import sequence

cfg = sequence(context=True, frozen=False)
cfg.fusion_head = "transformer"
cfg.context_window = 32
cfg.temporal_halo = cfg.context_window // 2
