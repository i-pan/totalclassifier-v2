"""Time all three planes of one in-memory RAS exam with native spacing or 1.5 mm resampling."""

import argparse
import json
import time
import nibabel as nib
import numpy as np
import torch
from totalclassifier import load_model, predict, canonical
from skp.paths import project_path

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("variant")
    p.add_argument("file")
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--iso", action="store_true")
    args = p.parse_args()
    img = canonical(nib.load(args.file))
    x = img.get_fdata(dtype=np.float32)
    m = load_model(
        args.variant, root=project_path("SKP_MODELS_DIR", args.name), device="cuda"
    )
    if args.compile:
        m = torch.compile(m, dynamic=True)
    times = []
    with torch.autocast(
        "cuda",
        enabled=args.precision != "fp32",
        dtype=torch.float16 if args.precision == "fp16" else torch.bfloat16,
    ):
        for _ in range(10):
            torch.cuda.synchronize()
            start = time.perf_counter()
            z = predict(
                m,
                x,
                batch_size=args.batch,
                spacing=img.header.get_zooms() if args.iso else None,
            )
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
            assert all(np.isfinite(v).all() for v in z.values())
    print(
        json.dumps(
            dict(
                model=args.variant,
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                precision=args.precision,
                batch=args.batch,
                iso=args.iso,
                compiled=args.compile,
                shape=x.shape,
                median_ms=np.median(times[3:]),
                samples_ms=times[3:],
            )
        )
    )
