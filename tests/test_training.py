import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.diffusion.schedules import LinearBetaSchedule
from src.diffusion.training import Trainer, TrainingConfig, add_noise_batch
from src.diffusion.unet import UNetConfig


def _tiny_unet_config() -> UNetConfig:
    return UNetConfig(
        image_size=16, in_channels=3, out_channels=3, base_channels=8,
        channel_multipliers=(1, 2), num_res_blocks=1, attention_resolutions=(),
        dropout=0.0, num_groups=4, time_embedding_dim=16,
    )


def _tiny_training_config(**overrides) -> TrainingConfig:
    defaults = dict(
        batch_size=2, num_epochs=1, use_amp=False, checkpoint_every_epochs=1,
        validate_every_epochs=1, sample_every_epochs=0, num_val_timesteps=2, seed=0,
    )
    defaults.update(overrides)
    return TrainingConfig(**defaults)


class _TinyImageDataset(torch.utils.data.Dataset):
    """Synthetic stand-in for IDRiDDiffusionDataset so these tests don't
    depend on the real dataset being present."""

    def __init__(self, n: int, size: int = 16):
        self.tensors = [torch.rand(3, size, size) * 2 - 1 for _ in range(n)]
        self.image_ids = [f"synthetic_{i}" for i in range(n)]

    def __len__(self):
        return len(self.tensors)

    def __getitem__(self, index):
        return {"image": self.tensors[index], "image_id": self.image_ids[index]}


def test_gradient_accumulation_takes_fewer_optimizer_steps(tmp_path):
    """With grad_accumulation_steps=N, the optimizer should step roughly
    n_batches/N times per epoch instead of once per batch — verifies the
    physical/effective batch size split actually changes update frequency,
    not just bookkeeping."""
    schedule = LinearBetaSchedule(num_timesteps=50)
    train_ds = _TinyImageDataset(8)
    val_ds = _TinyImageDataset(2)

    step_counts = {}
    for accum in (1, 4):
        trainer = Trainer(
            _tiny_unet_config(),
            _tiny_training_config(batch_size=1, grad_accumulation_steps=accum, sample_every_epochs=0),
            schedule, output_dir=tmp_path / f"accum_{accum}", device="cpu",
        )
        call_count = {"n": 0}
        original_step = trainer.optimizer.step

        def counting_step(*args, **kwargs):
            call_count["n"] += 1
            return original_step(*args, **kwargs)

        trainer.optimizer.step = counting_step
        trainer._train_one_epoch(torch.utils.data.DataLoader(train_ds, batch_size=1, shuffle=False, drop_last=True))
        step_counts[accum] = call_count["n"]

    assert step_counts[1] == 8  # one step per batch
    assert step_counts[4] == 2  # 8 batches / 4 accumulation steps
    assert step_counts[4] < step_counts[1]


def test_effective_batch_size_default_matches_phase0b_behavior(tmp_path):
    """grad_accumulation_steps defaults to 1, so existing Phase 0B configs
    (which never set it) are completely unaffected."""
    config = TrainingConfig(batch_size=4)
    assert config.grad_accumulation_steps == 1
    assert config.batch_size * config.grad_accumulation_steps == 4


def test_add_noise_batch_shapes_and_finiteness():
    schedule = LinearBetaSchedule(num_timesteps=100)
    x0 = torch.randn(4, 3, 16, 16)
    t = torch.randint(0, 100, (4,))
    x_t, noise = add_noise_batch(x0, t, schedule)
    assert x_t.shape == x0.shape
    assert noise.shape == x0.shape
    assert torch.isfinite(x_t).all()


def test_trainer_cpu_smoke_one_epoch(tmp_path):
    """K. CPU smoke test: forward, backward, optimizer, validation, and
    checkpointing all run end to end on CPU without error."""
    schedule = LinearBetaSchedule(num_timesteps=50)
    trainer = Trainer(_tiny_unet_config(), _tiny_training_config(), schedule, output_dir=tmp_path, device="cpu")
    train_ds = _TinyImageDataset(4)
    val_ds = _TinyImageDataset(2)

    result = trainer.fit(train_ds, val_ds)
    assert np.isfinite(result["final_train_loss"])
    assert np.isfinite(result["final_val_loss"])
    assert (tmp_path / "checkpoints" / "last.pt").exists()
    assert (tmp_path / "checkpoints" / "best.pt").exists()
    assert (tmp_path / "training" / "training_history.csv").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU smoke test only runs when a GPU is available")
def test_trainer_gpu_smoke_one_epoch(tmp_path):
    """L. GPU smoke test (skipped automatically if no GPU is present)."""
    schedule = LinearBetaSchedule(num_timesteps=50)
    trainer = Trainer(_tiny_unet_config(), _tiny_training_config(use_amp=True), schedule, output_dir=tmp_path, device="cuda")
    train_ds = _TinyImageDataset(4)
    val_ds = _TinyImageDataset(2)

    result = trainer.fit(train_ds, val_ds)
    assert np.isfinite(result["final_train_loss"])


def test_checkpoint_save_load_equivalence(tmp_path):
    """I. checkpoint save/load equivalence: a freshly restored model
    produces bit-identical weights to the one that was saved."""
    schedule = LinearBetaSchedule(num_timesteps=50)
    trainer_a = Trainer(_tiny_unet_config(), _tiny_training_config(), schedule, output_dir=tmp_path, device="cpu")
    trainer_a.save_checkpoint(trainer_a.checkpoints_dir / "ckpt.pt", epoch=3)

    trainer_b = Trainer(_tiny_unet_config(), _tiny_training_config(), schedule, output_dir=tmp_path / "b", device="cpu")
    resumed_epoch = trainer_b.load_checkpoint(trainer_a.checkpoints_dir / "ckpt.pt")

    assert resumed_epoch == 3
    assert trainer_b.start_epoch == 4
    for (name_a, p_a), (name_b, p_b) in zip(trainer_a.model.named_parameters(), trainer_b.model.named_parameters()):
        assert name_a == name_b
        assert torch.equal(p_a, p_b)


def test_evaluate_is_deterministic_across_repeated_calls():
    """J. deterministic evaluation: repeated calls to evaluate() on the
    same (untrained, unchanging) model and dataset give the exact same
    validation loss, since timesteps/noise are drawn from fixed seeds."""
    schedule = LinearBetaSchedule(num_timesteps=50)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        trainer = Trainer(_tiny_unet_config(), _tiny_training_config(), schedule, output_dir=d, device="cpu")
        val_ds = _TinyImageDataset(2)
        loss_a = trainer.evaluate(val_ds)
        loss_b = trainer.evaluate(val_ds)
        assert loss_a == loss_b
