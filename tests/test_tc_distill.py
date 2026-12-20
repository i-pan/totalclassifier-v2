import torch
from skp.tasks.tc_distill import Teacher, soft_loss
from skp.configs.j01 import cfg as femto
from skp.configs.j02 import cfg as atto
from skp.configs.f03 import cfg as control


def test_student_controls():
    for cfg in [femto, atto]:
        assert cfg.task == "tc_distill" and cfg.model == control.model
        assert cfg.image_height == cfg.image_width == 256
        assert cfg.num_epochs == control.num_epochs == 10
        assert cfg.batch_size == control.batch_size == 192
        assert cfg.optimizer_params == control.optimizer_params
        assert cfg.scheduler_params == control.scheduler_params
        assert cfg.neighbor_dropout == control.neighbor_dropout == 0.25
        assert cfg.target_order == control.target_order
    assert femto.backbone == control.backbone
    assert atto.backbone == "convnext_atto.d2_in1k"


def test_independent_kl_masks_and_freezes_teacher():
    student = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
    teacher = torch.tensor([[2.0, 4.0, -1.0]], requires_grad=True)
    valid = torch.tensor([[True, True, False]])
    value = soft_loss(student, teacher, valid, 2.0)
    assert value > 0
    value.backward()
    assert teacher.grad is None
    torch.testing.assert_close(
        student.grad, (0.5 - (teacher.detach() / 2).sigmoid()) * valid
    )
    assert soft_loss(teacher, teacher, valid, 2.0) == 0
    assert soft_loss(student, teacher, valid & False, 2.0) == 0


def test_teacher_preserves_order_isolation_and_chunk_boundaries():
    class Echo(torch.nn.Module):
        def forward(self, batch):
            x = batch["x"]
            assert x.shape[-2:] == (12, 12) and len(x) <= 2
            return {"logits": x.mean((-1, -2))}

    teacher = Teacher.__new__(Teacher)
    teacher.size = 12
    teacher.chunk = 2
    teacher.net = Echo().eval()
    x = (
        torch.arange(5 * 3 * 4.0)
        .reshape(5, 3, 4, 1, 1)
        .expand(-1, -1, -1, 8, 8)
        .clone()
    )
    x[1] = x[1, 1].clone()
    x.requires_grad_()
    z = teacher(x)
    assert not z.requires_grad
    torch.testing.assert_close(z, x[..., 0, 0])
