"""CPU integration check with a native XYZ mask supplied as a NumPy stream."""

import sys
import io
import cv2
import numpy as np
import torch
from skp.configs.d02 import cfg
from skp.datasets.totalclassifier import render_windows
from skp.models.classification.tc import Net
from skp.models.classification.tc_context import MaskAuxiliary, SliceContext
from skp.paths import project_path
from skp.tc.common import PLANES, release
from skp.tc.acquisition import affine
from skp.tc.store import orient


def probe(mask):
    torch.manual_seed(42)
    data = release()
    case = "s0000"
    label = data.labels.index("gluteus_maximus_left")
    assert data.index[case]["role"] == "train"
    assert tuple(data.index[case]["shape"]) == mask.shape
    cfg.pretrained = False
    model = Net(cfg).eval()
    checkpoint = project_path(
        "SKP_EXPERIMENTS_DIR",
        "d02",
        "slots-v100",
        "fixed_split",
        "checkpoints",
        "last.ckpt",
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["prediction_weights"] == "ema" and state["global_step"] == 30000
    model.load_state_dict(
        {k.removeprefix("model."): v for k, v in state["state_dict"].items()}
    )
    ctx = SliceContext()
    aux = MaskAuxiliary()
    for p in PLANES:
        stack = orient(mask, p)
        assert np.array_equal(
            stack.any((1, 2)), data.annotations(case, p)["raw"][:, label]
        )
        start = min(max(int(stack.sum((1, 2)).argmax()) - 4, 0), len(stack) - 9)
        clip = data.read(case, p, start, 9)
        assert clip["valid"][:, label].all() and clip["usable"].all()
        x = torch.from_numpy(np.stack([render_windows(hu) for hu in clip["hu"]]))
        maps = model.backbone(x * 2 - 1)
        features = maps[-1].mean((-1, -2))[None]
        z = model.linear(features)
        torch.testing.assert_close(ctx(features, z), z)
        torch.testing.assert_close(ctx.chunked(features, z, chunk=4), z)
        gt = torch.zeros(9, 117, 64, 64)
        matrix, _ = affine(*stack.shape[1:], "stretch")
        aligned = np.stack(
            [
                cv2.warpAffine(
                    m.astype("f"), matrix, (256, 256), flags=cv2.INTER_NEAREST
                )
                for m in stack[start : start + 9]
            ]
        )
        gt[:, label] = torch.nn.functional.max_pool2d(torch.from_numpy(aligned), 4)
        valid = torch.zeros(9, 117, dtype=torch.bool)
        valid[:, label] = True
        loss = aux.loss(maps, gt, valid)
        gradients = torch.autograd.grad(loss, [*maps, model.backbone.stem_0.weight])
        assert all(
            g.isfinite().all() and g.flatten(1).abs().sum(1).gt(0).all()
            for g in gradients
        )
        print(
            p,
            "9 slices, active targets",
            gt[:, label].flatten(1).any(1).sum().item(),
            "backward OK",
        )


if __name__ == "__main__":
    probe(np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False))
