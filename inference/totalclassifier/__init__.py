"""TotalClassifier v2. Volumes and bounds use RAS XYZ. Slice images use display HW."""

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import timm
from safetensors.torch import load_file

PLANES = ("sagittal", "coronal", "axial")
WINDOWS = ((250, 2500), (50, 400), (-600, 1500), (400, 1800))


class Classifier(nn.Module):
    """Input [B,3,4,H,W] or [B,4,H,W] in [0,1]. Outputs raw logits."""

    def __init__(self, config):
        super().__init__()
        self.labels = tuple(config["labels"])
        self.size = config["size"]
        self.thresholds = config["thresholds"]
        self.backbone = timm.create_model(
            config["backbone"],
            pretrained=False,
            features_only=True,
            in_chans=12,
            **config["args"],
        )
        self.linear = nn.Linear(
            self.backbone.feature_info.channels()[-1], len(self.labels)
        )

    def forward(self, x):
        if x.ndim == 4:
            x = x[:, None].expand(-1, 3, -1, -1, -1)
        if x.shape[1:] != (3, 4, self.size, self.size):
            raise ValueError("Invalid input channels or image size")
        return self.linear(self.backbone(x.flatten(1, 2) * 2 - 1)[-1].mean((2, 3)))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_model(
    variant="balanced",
    *,
    root=None,
    device="cpu",
    repo="ianpan/totalclassifier-v2",
    revision="v2.0.0",
):
    """Load one model. A local root bypasses Hub access entirely."""
    if variant not in ("fast", "balanced", "large"):
        raise ValueError(variant)

    def get(name):
        if root is not None:
            return Path(root) / name
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo, name, revision=revision))

    files = json.loads(get("release.json").read_text())["files"]

    def checked(name):
        key = f"{variant}/{name}"
        path = get(key)
        if digest(path) != files[key]["sha256"]:
            raise ValueError(f"File mismatch: {key}")
        return path

    model = Classifier(json.loads(checked("config.json").read_text()))
    model.load_state_dict(load_file(checked("model.safetensors")), strict=True)
    return model.eval().to(device)


def coords(n, k, ratio, device):
    return (
        torch.arange(k, device=device, dtype=torch.float64) - (k - 1) / 2
    ) * ratio + (n - 1) / 2


def iso(x, spacing):
    for axis in (2, 1, 0):
        s = spacing[axis]
        if s == 1.5:
            continue
        n = x.shape[axis]
        k = math.ceil(n * s / 1.5)
        width = 1.5 / s
        a = coords(n, k, width, x.device)[:, None]
        b = torch.arange(n, device=x.device, dtype=torch.float64)
        if width > 1:
            w = (
                torch.minimum(a + width / 2, b + 0.5)
                - torch.maximum(a - width / 2, b - 0.5)
            ).clamp_min(0)
        else:
            w = (1 - (a.clamp(0, n - 1) - b).abs()).clamp_min(0)
        v = x.movedim(axis, 0)
        x = (
            ((w / w.sum(1, keepdim=True)).float() @ v.flatten(1))
            .reshape(k, *v.shape[1:])
            .movedim(0, axis)
        )
    return x


def native(z, n, s):
    k = z.shape[1]
    a = coords(k, n, s / 1.5, z.device).clamp(0, k - 1)
    i = a.long()
    return torch.lerp(
        z[:, i], z[:, (i + 1).clamp_max(k - 1)], (a - i).float()[None, :, None]
    )


def render(frame, size, slot=None):
    h, w = frame.shape
    sx, sy = size / w, size / h
    matrix = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2]])
    x = np.full((4, size, size), 0.5, dtype="f")
    frame = frame.astype("f", copy=False)
    if slot is None:
        for j, (level, width) in enumerate(WINDOWS):
            cv2.warpAffine(
                np.clip((frame - (level - width / 2)) / width, 0, 1),
                matrix,
                (size, size),
                dst=x[j],
            )
    else:
        cv2.warpAffine(frame, matrix, (size, size), dst=x[slot])
    return x


def render_gpu(frames, size, slot):
    # OpenCV's linear warp uses 1/32-pixel coordinates. Zero outside the image.
    h, w = frames.shape[-2:]
    v = torch.arange(size, device=frames.device) + 0.5

    def coord(n):
        return ((v * n / size - 0.5) * 32 + 0.5).floor() / 32

    y, x = torch.meshgrid(coord(h), coord(w), indexing="ij")
    grid = torch.stack(((x + 0.5) * 2 / w - 1, (y + 0.5) * 2 / h - 1), -1)
    windows = torch.tensor(WINDOWS[:4], device=frames.device, dtype=torch.float32)
    width = windows[:, 1, None, None]
    lo = windows[:, 0, None, None] - width / 2
    blocks = []
    for b in frames.split(48):
        f = ((b[:, None] - lo) / width).clamp_(0, 1)
        if slot is not None:
            f.fill_(0.5)
            f[:, slot] = b
        blocks.append(
            torch.nn.functional.grid_sample(
                f, grid.expand(len(b), -1, -1, -1), align_corners=False
            )
        )
    result = torch.cat(blocks)
    if slot is not None:
        for j in range(4):
            if j != slot:
                result[:, j] = 0.5
    return result


def stack(model, frames, batch_size, slot, single):
    device = model.linear.weight.device
    if device.type == "cuda" and not isinstance(frames, torch.Tensor):
        frames = torch.from_numpy(np.ascontiguousarray(frames, dtype="f")).to(device)
    out = []
    # Carry one slice of context across minibatches.
    for a in range(0, len(frames), batch_size):
        b = min(len(frames), a + batch_size)
        lo, hi = max(a - 1, 0), min(b + 1, len(frames))
        if device.type == "cuda":
            x = render_gpu(frames[lo:hi], model.size, slot)
        else:
            x = torch.from_numpy(
                np.stack([render(x, model.size, slot) for x in frames[lo:hi]])
            )
        idx = torch.arange(a, b, device=device) - lo
        if not single:
            idx = (idx[:, None] + idx.new_tensor([-1, 0, 1])).clamp(0, len(x) - 1)
        out.append(model(x[idx]).float().cpu())
    return torch.cat(out)


def triple(value, positive=False):
    v = np.broadcast_to(np.asarray(value, float), (3,))
    if not np.isfinite(v).all() or (v < 0).any() or (positive and (v == 0).any()):
        raise ValueError("Invalid XYZ values")
    return v


@torch.inference_mode()
def predict(
    model, image, *, spacing=None, slot=None, batch_size=64, single=False, logits=False
):
    """Return a dict of native-axis [length,117] arrays or a single [117] vector."""
    x = np.asarray(image)
    if (
        model.training
        or x.ndim not in (2, 3)
        or not x.size
        or not np.isfinite(x).all()
        or batch_size < 1
    ):
        raise ValueError(
            "Expected a finite nonempty slice or RAS volume, eval model and positive batch size"
        )
    if slot is not None and (slot not in range(4) or x.min() < 0 or x.max() > 1):
        raise ValueError("Use slot 0..3 with prewindowed values in [0,1]")

    def finish(z):
        return (z if logits else z.sigmoid()).numpy()

    if x.ndim == 2:
        if spacing is not None:
            raise ValueError("Spacing applies to a volume only")
        return finish(stack(model, x[None], batch_size, slot, True)[0])
    shape = x.shape
    x = torch.from_numpy(np.ascontiguousarray(x, dtype="f")).to(
        model.linear.weight.device
    )
    if spacing is not None:
        spacing = triple(spacing, True)
        if min(shape) == 1 and not np.allclose(spacing, 1.5):
            raise ValueError("Use a native singleton stack or supply a 2-D image")
        x = iso(x, spacing)
    result = {}
    for axis, axes in enumerate(((0, 2, 1), (1, 2, 0), (2, 1, 0))):
        frames = x.permute(axes)
        frames = frames.flip(1) if x.is_cuda else frames.numpy()[:, ::-1, :]
        z = stack(model, frames, batch_size, slot, single)
        if spacing is not None:
            z = native(z[None], shape[axis], spacing[axis])[0]
        result[PLANES[axis]] = finish(z)
    return result


def interval(values, high, low, gap, minimum, component):
    ix = np.flatnonzero(values >= low)
    runs = []
    for run in np.split(ix, np.flatnonzero(np.diff(ix) > gap + 1) + 1):
        if len(run) >= minimum and values[run].max() >= high:
            runs.append((int(run[0]), int(run[-1]) + 1, float(values[run].sum())))
    if not runs:
        return None
    if component == "strongest":
        return max(runs, key=lambda r: r[2])[:2]
    return runs[0][0], runs[-1][1]


def crop(
    model,
    volume,
    predictions,
    labels,
    *,
    threshold=None,
    low=None,
    gap=0,
    minimum=1,
    component="all",
    axes=PLANES,
    margin_mm=0,
    spacing=None,
    margin_vox=0,
    margin_fraction=0,
):
    """Return (view, slices) or None. Combine complete per-organ boxes by union."""
    if isinstance(labels, str):
        labels = [labels]
    if isinstance(axes, str):
        axes = (axes,)
    high = model.thresholds["box"] if threshold is None else threshold
    low = high if low is None else low
    if (
        not 0 <= low <= high <= 1
        or gap < 0
        or minimum < 1
        or component not in ("all", "strongest")
        or not axes
        or set(axes) - set(PLANES)
        or volume.ndim != 3
    ):
        raise ValueError("Invalid crop settings")
    boxes = []
    for label in labels:
        j = model.labels.index(label)
        box = []
        for i, p in enumerate(PLANES):
            if p not in axes:
                box.append((0, volume.shape[i]))
                continue
            v = np.asarray(predictions[p])
            if (
                v.shape != (volume.shape[i], len(model.labels))
                or not np.isfinite(v[:, j]).all()
                or np.any((v[:, j] < 0) | (v[:, j] > 1))
            ):
                raise ValueError("Expected native-grid probabilities")
            span = interval(v[:, j], high, low, gap, minimum, component)
            if span is None:
                break
            box.append(span)
        if len(box) == 3:
            boxes.append(box)
    if not boxes:
        return None
    a = np.min(boxes, 0)[:, 0]
    b = np.max(boxes, 0)[:, 1]

    def margins(value):
        v = np.broadcast_to(np.asarray(value, float), (2, 3))
        if not np.isfinite(v).all() or (v < 0).any():
            raise ValueError("Margins must be finite and nonnegative")
        return v

    m = margins(margin_vox) + margins(margin_fraction) * (b - a)
    if np.any(margin_mm):
        if spacing is None:
            raise ValueError("Millimeter margins need XYZ spacing")
        m = m + margins(margin_mm) / triple(spacing, True)
    left, right = np.ceil(m).astype(int)
    slices = tuple(
        slice(int(start), int(stop))
        for start, stop in zip(
            np.maximum(0, a - left), np.minimum(volume.shape, b + right)
        )
    )
    return volume[slices], slices


def canonical(image):
    """Return a RAS NIfTI image, rejecting strongly oblique or sheared geometry."""
    import nibabel as nib

    out = nib.as_closest_canonical(image)
    if len(out.shape) != 3 or not np.allclose(
        out.affine[:3, :3] / np.asarray(out.header.get_zooms()), np.eye(3), atol=0.01
    ):
        raise ValueError(
            "Reslice oblique/sheared images onto an orthogonal RAS grid first"
        )
    return out
