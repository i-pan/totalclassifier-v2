import time
import torch
from skp.tasks.classification import Task as ClassificationTask


class Task(ClassificationTask):
    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self.started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()

    def on_before_optimizer_step(self, optimizer):
        if self.global_step % 50 == 0:
            norms = [
                p.grad.detach().norm()
                for p in self.model.parameters()
                if p.grad is not None
            ]
            self.log(
                "train/grad_norm",
                torch.stack(norms).norm(),
                on_step=True,
                on_epoch=False,
            )

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        if self.trainer.training or self.trainer.sanity_checking:
            return
        if self.trainer.state.fn == "fit" and hasattr(self, "started"):
            elapsed = time.monotonic() - self.started
            self.log(
                "train/images_per_sec",
                self.trainer.num_training_batches
                * self.cfg.get("slice_batch_size", self.cfg.batch_size)
                / elapsed,
                on_epoch=True,
            )
            self.log(
                "train/peak_gib",
                torch.cuda.max_memory_allocated() / 2**30,
                on_epoch=True,
            )
