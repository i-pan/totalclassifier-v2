from types import SimpleNamespace
import numpy as np

from skp.configs.e02 import cfg
from skp.configs.tc_clip import mixed_sampling
from skp.datasets.tc_mixed import Dataset
from skp.tasks.utils import build_dataloader, training_batches_per_epoch
from skp.tc.coverage import runs, packs, stream


def test_full_cycles_and_resume():
    view = SimpleNamespace(
        ranges={"p": (1, 12)},
        starts=np.array([9, 0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 15]),
        ends=np.array([1, 4, 12]),
    )
    spans = runs(view, "p")
    assert spans == [(1, 4), (4, 6), (6, 11), (11, 12)]
    for single in (True, False):

        def collect(epoch, steps):
            batches = list(
                packs(stream(spans, (3, 5), 42, 1, epoch, steps, 4, single), 4)
            )
            assert len(batches) == steps
            flat = []
            for batch in batches:
                assert sum(n for i, n in batch) == 4
                for i, n in batch:
                    assert any(a <= i < i + n <= b for a, b in spans)
                    flat.extend(range(i, i + n))
            return flat

        full = collect(0, 11)
        assert full == sum([collect(i, 1) for i in range(11)], [])
        for start in range(0, 44, 11):
            assert sorted(full[start : start + 11]) == list(range(1, 12))


def test_mixed_loader():
    c = mixed_sampling(cfg)
    c.num_workers = 0
    c.pin_memory = False
    ds = Dataset(c, "train")
    loader = build_dataloader(c, ds, "train")
    assert len(loader) == training_batches_per_epoch(c, ds) == 2000
    batch = next(iter(loader))
    assert tuple(batch["x"].shape) == (192, 4, 256, 256)
    assert batch["plane"].bincount().tolist() == [64] * 3
    assert 96 <= batch["lengths"].count(1) < 192
    assert cfg.batch_size == 24
