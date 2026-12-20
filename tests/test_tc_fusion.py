import pytest
import torch
from skp.models.classification.tc_fusion import FeatureFusion


@pytest.mark.parametrize("kind", ["bigru", "transformer"])
def test_fusion_identity_gradients_and_direction(kind):
    torch.manual_seed(57)
    head = FeatureFusion(16, kind)
    x = torch.randn(3, 19, 16)
    initial = head(x)
    torch.testing.assert_close(initial, x, atol=0, rtol=0)
    initial.square().mean().backward()
    assert head.out.weight.grad.norm() > 0
    with torch.no_grad():
        head.out.weight.normal_(std=0.04)
    head.zero_grad()
    y = head(x)
    y.square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
        for p in head.encoder.parameters()
    )
    torch.testing.assert_close(head(x[:, :1]), x[:, :1], atol=0, rtol=0)
    assert not torch.allclose(y, head(x.flip(1)).flip(1))
    torch.testing.assert_close(head(x[:1]), y[:1], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kind", ["bigru", "transformer"])
@torch.no_grad()
def test_overlapping_core_equivalence(kind):
    head = FeatureFusion(12, kind).eval()
    head.out.weight.normal_(std=0.05)
    for n in (1, 2, 16, 32, 33, 129, 144, 145, 256, 289):
        x = torch.randn(1, n, 12)
        cores = []
        for start in range(0, n, 128):
            a, b = max(0, start - 16), min(n, start + 144)
            z = head(x[:, a:b])
            cores.append(z[:, start - a : start - a + 128])
        torch.testing.assert_close(torch.cat(cores, dim=1), head(x))
