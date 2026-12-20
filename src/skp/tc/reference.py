"""A00. Strictly load the pinned published weights without executing remote code."""

import ast
import time
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
import timm
from huggingface_hub.constants import HF_HUB_CACHE
from safetensors.torch import load_file
from .common import release, PLANES, score, project_path
from .store import sha

REV = "7c00963bf5d7a5d290f150862689e2e6c6b83e98"


class Published(nn.Module):
    def __init__(self, labels):
        super().__init__()
        folder = (
            Path(HF_HUB_CACHE) / "models--ianpan--total-classifier" / "snapshots" / REV
        )
        f = folder / "model.safetensors"
        assert (
            sha(f) == "235e8d4cb902c53b68c91e0e61c7837dcda376508eae7b9896a5631ca75b3a0b"
        )
        index = ast.literal_eval(
            ast.parse((folder / "label2index.py").read_text()).body[0].value
        )
        self.columns = [index[k] for k in labels]
        self.backbone = timm.create_model(
            "tf_efficientnetv2_b0",
            features_only=True,
            in_chans=1,
            num_classes=0,
            global_pool="",
        )
        self.head = nn.Module()
        self.head.rnn = nn.GRU(192, 96, batch_first=True, bidirectional=True)
        self.head.linear = nn.Linear(192, 117)
        self.load_state_dict(load_file(f), strict=True)

    def encode(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.backbone(x)[-1].float().mean((2, 3))

    def classify(self, h, single):
        x = h[:, None] if single else h[None]
        return self.head.linear(x + self.head.rnn(x)[0]).reshape(-1, 117)[
            :, self.columns
        ]


def prepare(x, mode):
    if mode == "soft":
        x = ((np.clip(x, -150, 250) + 150) / 400 * 255).astype("uint8")
        return np.stack([cv2.resize(a, (256, 256)) for a in x]).astype("f") / 127.5 - 1
    from .reader import Transform

    return (
        Transform().apply(
            dict(
                hu=x,
                image_id="",
                role="dev",
                plane="axial",
                targets=np.array([]),
                valid=np.array([]),
                indices=np.array([]),
            ),
            None,
        )["image"][:, 0]
        * 2
        - 1
    )


def orient(x, k):
    if k & 4:
        x = x.transpose(0, 2, 1)
    if k & 2:
        x = x[:, ::-1]
    if k & 1:
        x = x[:, :, ::-1]
    return np.ascontiguousarray(x)


@torch.inference_mode()
def probe():
    ds = release()
    labels = [label for label in ds.labels if label != "vertebrae_L6"]
    net = Published(labels).cuda().eval()
    for p in PLANES:
        out = []
        for i in [
            "s0001",
            "s0086",
            "s1953",
            "s2093",
            "s0000",
            "s0016",
            "s0102",
            "s0003",
            "s0078",
            "s0449",
            "s0197",
            "s0183",
        ]:
            if ds.index[i]["role"] != "train":
                continue
            a, b = ds.bounds(i, p)
            d = ds.read(i, p, 0, b - a)
            ix = np.linspace(0, b - a - 1, 48).astype(int)
            x = prepare(d["hu"][ix], "soft")
            y = (
                torch.from_numpy(np.delete(d["targets"][ix], 104, axis=1))
                .float()
                .cuda()
            )
            v = torch.from_numpy(np.delete(d["valid"][ix], 104, axis=1)).cuda()
            vals = []
            for k in range(8):
                h = net.encode(torch.from_numpy(orient(x, k)).cuda()[:, None])
                for rev in (0, 1):
                    z = net.classify(h.flip(0) if rev else h, False)
                    if rev:
                        z = z.flip(0)
                    vals.append(
                        torch.nn.functional.binary_cross_entropy_with_logits(
                            z[v], y[v]
                        ).item()
                    )
            out.append(vals)
        print(p, np.round(np.mean(out, 0).reshape(8, 2), 4), flush=True)


@torch.inference_mode()
def evaluate(mode, ds, net, labels, root, *, subset=None, preprocess=prepare):
    truth = []
    planes = []
    ids = []
    timings = []
    outputs = {"single": [], "series": []}
    for i, rec in ds.index.items():
        if rec["role"] != "dev" or (subset is not None and i not in subset):
            continue
        for j, p in enumerate(PLANES):
            n = rec["shape"][j]
            d = ds.read(i, p, 0, n)
            truth.append(np.delete(d["raw"], ds.labels.index("vertebrae_L6"), axis=1))
            ids.extend(f"{i}/{p}/{k}" for k in range(n))
            planes.extend([j] * n)
            torch.cuda.synchronize()
            t = time.perf_counter()
            x = orient(preprocess(d["hu"], mode), 1)
            h = torch.cat(
                [
                    net.encode(torch.from_numpy(x[k : k + 128]).cuda()[:, None])
                    for k in range(0, n, 128)
                ]
            )
            # DICOM anatomical order increases inferior to superior, anterior to posterior, right to left.
            rev = p != "axial"
            pred = net.classify(h.flip(0) if rev else h, False)
            outputs["series"].append((pred.flip(0) if rev else pred).cpu().numpy())
            timings.append([i, p, n, time.perf_counter() - t])
            outputs["single"].append(net.classify(h, True).cpu().numpy())
        if len(timings) % 60 == 0:
            print(mode, len(timings) // 3, "studies", flush=True)
    expected = (
        79690 if subset is None else sum(sum(ds.index[i]["shape"]) for i in subset)
    )
    assert len(set(ids)) == len(ids) == expected
    y = np.concatenate(truth)
    planes = np.asarray(planes)
    for key, values in outputs.items():
        z = np.concatenate(values)
        metrics, ap = score(y, z, planes, labels)
        print(mode, key, metrics, flush=True)
        name = mode + "_" + key
        np.savez_compressed(
            root / (name + ".npz"),
            sample_ids=ids,
            labels=labels,
            targets=y,
            logits=z,
            ap=ap,
        )
        (root / (name + ".json")).write_text(json.dumps(metrics, indent=2))
        import mlflow

        mlflow.log_metrics({name + "_" + k: v for k, v in metrics.items()})
    (root / (mode + "_timings.json")).write_text(json.dumps(timings))


if __name__ == "__main__":
    import mlflow
    import os

    cv2.setNumThreads(1)
    ds = release()
    labels = [label for label in ds.labels if label != "vertebrae_L6"]
    net = Published(labels).cuda().eval()
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment("totalclassifier")
    root = project_path("SKP_EXPERIMENTS_DIR", "a00", os.environ["TC_RUN"])
    root.mkdir(parents=True, exist_ok=False)
    with mlflow.start_run(run_name="a00_" + root.name) as run:
        print(root, run.info.run_id, flush=True)
        mlflow.log_params(
            dict(
                revision=REV,
                dataset=ds.fingerprint,
                split="dev",
                chunk=128,
                precision="bf16 CNN / float32 GRU",
                orientation="anterior/superior up, reverse columns; reverse nonaxial series",
            )
        )
        for mode in ["broad", "soft"]:
            evaluate(mode, ds, net, labels, root)
