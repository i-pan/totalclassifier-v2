from .tc_clip import experiment, mixed_sampling


def sequence(context, frozen):
    cfg = mixed_sampling(experiment(context, False))
    cfg.tc_control = "f01"
    cfg.dataset = "tc_sequence"
    cfg.model = "classification.tc_sequence"
    cfg.metrics = ["tc.SequenceAP"]
    cfg.stem_mode = "stack"
    cfg.pretrained = False
    cfg.parent_sha256 = (
        "95fd2a654ca495741bdc6018015e727f0d24e96cc9bd8a9a5f4503b54e5c971d"
    )
    cfg.frozen_encoder = frozen
    cfg.num_epochs = 5
    cfg.optimizer_params["lr"] = 1e-5
    cfg.parameter_groups = [
        {"match": "context.", "lr": 1e-4},
        {"match": "bias", "weight_decay": 0.0},
    ]
    peaks = ([1e-4] if context else []) + ([] if frozen else [1e-5, 1e-5])
    cfg.scheduler_params = dict(
        warmup_steps=500,
        max_lr=peaks,
        init_lr=[v * 0.02 for v in peaks],
        final_lr=[v * 0.002 for v in peaks],
    )
    return cfg
