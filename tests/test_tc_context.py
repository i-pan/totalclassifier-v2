import pytest
import torch
from skp.models.classification.tc_context import SliceContext, MaskAuxiliary
from skp.models.classification.tc import Net
from skp.configs.d05 import cfg


def test_context():
    ctx = SliceContext(16, 5, width=8)
    features = torch.randn(2, 55, 16, requires_grad=True)
    z = torch.randn(2, 55, 5)
    assert torch.equal(ctx(features, z), z)
    ctx(features, z).square().mean().backward()
    assert ctx.out.weight.grad.abs().sum() > 0
    with torch.no_grad():
        ctx.out.weight.normal_(std=0.1)
    assert torch.equal(ctx(features[:, :1], z[:, :1]), z[:, :1])
    ref = ctx(features, z)
    for n in [1, 7, 16, 128]:
        torch.testing.assert_close(ctx.chunked(features, z, n), ref)
    grad = torch.autograd.grad(ref[0, 27].sum(), features)[0]
    assert grad[0, 20:35].abs().sum(-1).gt(0).all()
    assert not grad[0, :20].any() and not grad[0, 35:].any() and not grad[1].any()


def test_aux_all_slices(monkeypatch):
    monkeypatch.setattr(cfg, "pretrained", False)
    net = Net(cfg)
    maps = net.backbone(torch.randn(3, 4, 256, 256))
    aux = MaskAuxiliary()
    targets = torch.zeros(3, 117, 64, 64)
    targets[:, 1:3, 12:36, 5:30] = 1
    valid = torch.ones(3, 117, dtype=torch.bool)
    valid[:, 0] = False
    loss = aux.loss(maps, targets, valid)
    assert torch.isfinite(loss)
    grads = torch.autograd.grad(loss, [*maps, aux.head[-1].weight])
    for g in grads[:-1]:
        assert g.flatten(1).abs().sum(1).gt(0).all()
    assert not grads[-1][0].any()
    assert aux.loss(maps, targets, ~torch.ones_like(valid)) == 0
    with pytest.raises(RuntimeError):
        aux.eval()(maps)
