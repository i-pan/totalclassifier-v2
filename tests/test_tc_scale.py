from skp.configs.f03 import cfg as control
from skp.configs.i01 import cfg as i01
from skp.configs.i02 import cfg as i02
from skp.configs.i03 import cfg as i03


def test_scale_grid():
    assert [(c.backbone, c.image_height) for c in (control, i01, i02, i03)] == [
        (backbone, size)
        for backbone in ("convnext_femto.d1_in1k", "convnext_tiny.fb_in1k")
        for size in (256, 320)
    ]
    for cfg in (i01, i02, i03):
        assert cfg.image_width == cfg.image_height
        assert cfg.num_epochs == control.num_epochs == 10
        assert cfg.batch_size == control.batch_size == 192
        assert cfg.scheduler_params == control.scheduler_params
        assert cfg.optimizer_params == control.optimizer_params
        assert cfg.neighbor_dropout == control.neighbor_dropout == 0.25
        assert cfg.stem_mode == control.stem_mode == "stack"


def test_scale_extensions():
    from skp.configs.i04 import cfg as resolution
    from skp.configs.i05 import cfg as capacity
    from skp.configs.i06 import cfg as masks

    for cfg in (resolution, capacity, masks):
        assert cfg.tc_control == "i03"
        assert cfg.num_workers == 4
        assert cfg.num_epochs == i03.num_epochs == 10
        assert cfg.scheduler_params == i03.scheduler_params
        assert cfg.optimizer_params == i03.optimizer_params
        assert cfg.batch_size == i03.batch_size == 192
        assert cfg.neighbor_dropout == i03.neighbor_dropout == 0.25
        assert cfg.target_order == i03.target_order
        assert cfg.image_width == cfg.image_height
    assert resolution.image_width == 384
    assert capacity.image_width == masks.image_width == i03.image_width == 320
    assert capacity.backbone == "convnext_small.fb_in1k"
    assert resolution.backbone == masks.backbone == i03.backbone
    assert masks.stack_neighbors and masks.aux_masks
    assert masks.aux_weight == 0.25 and masks.aux_pos_weight == 10
    assert masks.model == "classification.tc_auxiliary"


def test_auxiliary_teachers():
    from skp.configs.i04 import cfg as resolution
    from skp.configs.i05 import cfg as capacity
    from skp.configs.i07 import cfg as small
    from skp.configs.i08 import cfg as tiny

    for model, baseline in [(small, capacity), (tiny, resolution)]:
        assert model.backbone == baseline.backbone
        assert model.image_height == model.image_width == baseline.image_width
        assert model.num_workers == 4
        assert model.batch_size == baseline.batch_size == 192
        assert model.num_epochs == baseline.num_epochs == 10
        assert model.scheduler_params == baseline.scheduler_params
        assert model.optimizer_params == baseline.optimizer_params
        assert model.target_order == baseline.target_order
        assert model.stack_neighbors and model.aux_masks
        assert model.aux_weight == 0.25 and model.aux_pos_weight == 10
