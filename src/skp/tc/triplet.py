"""Inference on a single ordered stack, never across planes or studies."""

import torch


def stack_logits(model, frames, chunk_size=128):
    """Return one 117-label vector per frame from [T,4,H,W] windowed input.

    Supply one contiguous stack in native index order, with intensities in
    [0,1] and missing windows at 0.5. Use a separate call for each stack.
    """
    if (
        model.training
        or frames.ndim != 4
        or frames.size(1) != 4
        or not len(frames)
        or chunk_size < 1
    ):
        raise ValueError(
            "Expected eval mode, a nonempty [T,4,H,W] stack and positive chunk size"
        )
    results = []
    with torch.inference_mode():
        for start in range(0, len(frames), chunk_size):
            centers = torch.arange(
                start, min(start + chunk_size, len(frames)), device=frames.device
            )
            neighbors = (centers[:, None] + centers.new_tensor([-1, 0, 1])).clamp(
                0, len(frames) - 1
            )
            results.append(model.predict(frames[neighbors]))
        return torch.cat(results)
