from skp.configs import Config
from skp.configs.defaults import (
    runtime_defaults,
    dataloader_defaults,
    classification_2d_defaults,
)
from skp.tc.common import release


def baseline(random_window):
    cfg = Config()
    runtime_defaults(cfg)
    dataloader_defaults(cfg)
    classification_2d_defaults(cfg)
    data = release()
    cfg.project = "totalclassifier"
    cfg.data_dir = str(data.root)
    cfg.data_provenance = {"version": data.version, "sha256": data.fingerprint}
    cfg.target_order = list(data.labels)
    cfg.seed = 42
    cfg.required_world_size = 1
    cfg.fold = None
    cfg.split_column = "role"
    cfg.train_split_values = ["train"]
    cfg.val_split_values = ["dev"]
    cfg.dataset = "totalclassifier"
    cfg.sampler = "PlaneSampler"
    cfg.task = "tc"
    cfg.model = "classification.tc"
    cfg.backbone = "tf_efficientnetv2_b0.in1k"
    cfg.pretrained = True
    cfg.features_only = True
    cfg.num_input_channels = 1
    cfg.num_classes = 117
    cfg.image_height = cfg.image_width = 256
    cfg.normalization = "linear"
    cfg.normalization_params = {
        "input_min": 0,
        "input_max": 1,
        "output_min": -1,
        "output_max": 1,
    }
    cfg.random_window = random_window
    cfg.dropout = 0.1
    cfg.pool = "avg"
    cfg.loss = "tc.MaskedBCE"
    cfg.loss_params = {}
    cfg.batch_size = 192
    cfg.val_batch_size = 256
    cfg.num_workers = 8
    cfg.num_epochs = 15
    cfg.num_iterations_per_epoch = 2000
    cfg.optimizer = "AdamW"
    cfg.optimizer_params = {
        "lr": 0.0005,
        "weight_decay": 0.01,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
    }
    cfg.parameter_groups = [
        {"match": name, "weight_decay": 0.0} for name in ["bias", "bn"]
    ]
    cfg.scheduler = "LinearWarmupCosineAnnealingLR"
    cfg.scheduler_params = {"warmup_steps": 1500, "init_lr": 1e-5, "final_lr": 1e-6}
    cfg.scheduler_interval = "step"
    cfg.metrics = ["tc.PlaneAP"]
    cfg.val_metric = "map_macro"
    cfg.val_track = "max"
    cfg.prediction_export = True
    cfg.save_top_k = 2
    cfg.log_gpu_stats = True
    cfg.gpu_stats_log_step_interval = 100
    cfg.log_grad_norm = True
    return cfg
