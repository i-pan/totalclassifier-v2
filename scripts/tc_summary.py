"""Summarize like-for-like evaluation reports without exporting per-study records."""

import argparse
import csv
import json
from pathlib import Path
from skp.paths import project_path
from skp.tc.store import sha, PLANES


def summarize(folder, release, variants, rsna):
    for v in variants:
        stages = [("dev", m) for m in ["native", "single", "soft", "lung"]] + [
            ("reserve", "native"),
            ("test", "native"),
        ]
        if rsna:
            stages += [("rsna", m) for m in ("iso", "native", "single")]
        for stage, mode in stages:
            path = folder / f"{v}-{stage}-{mode}.json"
            m = json.loads(path.read_text())
            if (
                (
                    stage == "rsna"
                    and (
                        m.get("cohort")
                        != "4ccd66543e03af31044ca63d040686faa573234e30b244053343ade476f5daa0"
                        or m.get("supported") != 116
                    )
                )
                or (stage != "rsna" and m.get("role") != stage)
                or set(m["boxes"]) != {"0", "5", "10"}
                or m["release"] != release
                or m["variant"] != v
                or m["mode"] != mode
                or m["studies"]
                != {"dev": 120, "reserve": 80, "test": 109, "rsna": 200}[stage]
            ):
                raise ValueError(f"Inconsistent result: {path.name}")
            for pad, scores in m["boxes"].items():
                yield dict(
                    variant=v,
                    cohort=stage,
                    mode=mode,
                    studies=m["studies"],
                    **{p + "_n": len(m[p]["labels"]) for p in PLANES},
                    **{p + "_ap": m[p]["mean"] for p in PLANES},
                    mean_ap=m["map"],
                    margin_voxels=int(pad),
                    **scores,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("output", type=Path)
    p.add_argument("--rsna", action="store_true")
    p.add_argument("--variants", nargs="+", default=["fast", "balanced", "large"])
    args = p.parse_args()
    rows = list(
        summarize(
            project_path("SKP_REPORTS_DIR", args.name),
            sha(project_path("SKP_MODELS_DIR", args.name, "release.json")),
            args.variants,
            args.rsna,
        )
    )
    with args.output.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
