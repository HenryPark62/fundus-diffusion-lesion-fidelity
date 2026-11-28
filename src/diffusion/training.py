"""DDPM training loop for Phase 0B.

Standard noise-prediction objective only:
    L = E[|| epsilon - epsilon_theta(x_t, t) ||^2]
No lesion-mask supervision — the generative model must learn retinal
structure without being optimized to preserve MA, or the later Phase 0C
recoverability experiment would be confounded by construction.

Reuses existing infrastructure rather than duplicating it:
:class:`~src.diffusion.schedules.NoiseSchedule` for the forward process,
:class:`~src.diffusion.ddpm.DDPMSampler` for reverse sampling (partial
reconstruction, arbitrary start timestep), :func:`~src.utils.seed.set_global_seed`
/ :func:`~src.utils.seed.seeded_generator` for RNG control, and
:func:`~src.utils.checks.check_finite` for numerical sanity checks.
"""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.diffusion.base_sampler import corrupt
from src.diffusion.ddpm import DDPMSampler
from src.diffusion.model_wrapper import NetworkDenoiser
from src.diffusion.schedules import NoiseSchedule
from src.diffusion.unet import UNet, UNetConfig, count_parameters
from src.utils.checks import check_finite
from src.utils.logging_utils import get_logger
from src.utils.seed import set_global_seed


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 4
    """Physical (per-step, on-device) batch size."""
    grad_accumulation_steps: int = 1
    """Micro-batches accumulated before each optimizer step. effective_batch_size
    = batch_size * grad_accumulation_steps. Exists so a resolution/memory
    change can be absorbed without changing the effective optimization
    regime (see Phase 0B-R report) — with the default of 1 this is exactly
    Phase 0B's original per-batch step, unchanged."""
    num_epochs: int = 100
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    grad_clip_norm: float | None = 1.0
    use_amp: bool = True
    lr_schedule: str = "constant"  # "constant" | "cosine"
    checkpoint_every_epochs: int = 10
    validate_every_epochs: int = 5
    sample_every_epochs: int = 20
    qualitative_reverse_steps: int = 100
    """Ancestral reverse steps used for the periodic training-time preview
    samples (subsampled from the full T for speed — this is a monitoring
    aid, not the final reconstruction QC, which uses the full chain)."""
    num_val_timesteps: int = 10
    """Validation loss is averaged over this many fixed, evenly log-spaced
    timesteps per validation image, with a fixed seed per timestep, so it
    is directly comparable across epochs (not just a single random draw)."""
    val_seed_base: int = 500_000
    num_qualitative_samples: int = 4
    qualitative_sample_ids: tuple[str, ...] = ()
    """Fixed validation image ids to render at sample_every_epochs
    intervals — set once in configuration, never cherry-picked per epoch."""
    qualitative_corruption_ts: tuple[int, ...] = ()
    qualitative_seed: int = 999_000
    seed: int = 1234
    num_workers: int = 0


def add_noise_batch(x0: torch.Tensor, t: torch.Tensor, schedule: NoiseSchedule) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized forward corruption for training batches: one independent
    random timestep per batch element. Same closed-form q(x_t | x0) as
    :func:`~src.diffusion.base_sampler.corrupt`, just batched over a
    per-sample `t` (which `corrupt` — one shared `t` per call — does not
    support), so the training loop can use a fresh random timestep per
    example per step without a per-sample Python loop."""
    device = x0.device
    alphas_cumprod = schedule.alphas_cumprod().to(device)
    a_bar = alphas_cumprod[t].view(-1, *([1] * (x0.dim() - 1)))
    noise = torch.randn_like(x0)
    x_t = a_bar.sqrt() * x0 + (1 - a_bar).sqrt() * noise
    return x_t, noise


class Trainer:
    def __init__(
        self,
        unet_config: UNetConfig,
        training_config: TrainingConfig,
        schedule: NoiseSchedule,
        output_dir: str | Path,
        device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.unet_config = unet_config
        self.config = training_config
        self.schedule = schedule
        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.training_dir = self.output_dir / "training"
        self.samples_dir = self.output_dir / "samples"
        for d in (self.checkpoints_dir, self.training_dir, self.samples_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.logger = get_logger("phase0b_trainer", log_file=self.output_dir / "logs" / "training.log")

        set_global_seed(training_config.seed)
        self.model = UNet(unet_config).to(self.device)
        self.param_count = count_parameters(self.model)
        effective_batch = training_config.batch_size * training_config.grad_accumulation_steps
        self.logger.info(f"UNet parameter count: {self.param_count:,}")
        self.logger.info(f"physical_batch_size={training_config.batch_size} "
                          f"grad_accumulation_steps={training_config.grad_accumulation_steps} "
                          f"effective_batch_size={effective_batch}")

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=training_config.learning_rate, weight_decay=training_config.weight_decay
        )
        self.lr_scheduler = None
        if training_config.lr_schedule == "cosine":
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=training_config.num_epochs
            )
        elif training_config.lr_schedule != "constant":
            raise ValueError(f"Unknown lr_schedule {training_config.lr_schedule!r}")

        self.scaler = torch.amp.GradScaler(self.device.type, enabled=training_config.use_amp and self.device.type == "cuda")
        self.sampler = DDPMSampler(schedule=schedule, denoiser=NetworkDenoiser(self.model, checkpoint_id="in-training"))

        self.start_epoch = 0
        self.best_val_loss = float("inf")
        self.history_path = self.training_dir / "training_history.csv"
        if not self.history_path.exists():
            with open(self.history_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "learning_rate", "epoch_seconds", "peak_gpu_mem_mb"])

    # ------------------------------------------------------------------ #
    def fit(self, train_dataset, val_dataset) -> dict:
        train_loader = DataLoader(
            train_dataset, batch_size=self.config.batch_size, shuffle=True,
            num_workers=self.config.num_workers, drop_last=True,
        )

        final_val_loss = None
        for epoch in range(self.start_epoch, self.config.num_epochs):
            start = time.time()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()

            train_loss = self._train_one_epoch(train_loader)

            val_loss = None
            if epoch % self.config.validate_every_epochs == 0 or epoch == self.config.num_epochs - 1:
                val_loss = self.evaluate(val_dataset)
                final_val_loss = val_loss
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(self.checkpoints_dir / "best.pt", epoch)
                    self.logger.info(f"epoch {epoch}: new best val_loss={val_loss:.6f}")

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            current_lr = self.optimizer.param_groups[0]["lr"]

            if epoch % self.config.checkpoint_every_epochs == 0 or epoch == self.config.num_epochs - 1:
                self.save_checkpoint(self.checkpoints_dir / "last.pt", epoch)

            if self.config.sample_every_epochs > 0 and epoch % self.config.sample_every_epochs == 0:
                self.generate_qualitative_samples(epoch, val_dataset)

            # Timed after checkpointing/sampling too, so a logged epoch's
            # wall-clock cost reflects everything that happened in it.
            peak_mem = torch.cuda.max_memory_allocated() / 1e6 if self.device.type == "cuda" else None
            elapsed = time.time() - start

            with open(self.history_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([epoch, train_loss, val_loss, current_lr, elapsed, peak_mem])

            self.logger.info(
                f"epoch {epoch}: train_loss={train_loss:.6f} val_loss={val_loss} "
                f"lr={current_lr:.2e} time={elapsed:.1f}s peak_mem_mb={peak_mem}"
            )

        return {"final_train_loss": train_loss, "final_val_loss": final_val_loss, "best_val_loss": self.best_val_loss}

    # ------------------------------------------------------------------ #
    def _train_one_epoch(self, train_loader: DataLoader) -> float:
        self.model.train()
        losses = []
        accum_steps = self.config.grad_accumulation_steps
        n_batches = len(train_loader)

        self.optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(train_loader):
            x0 = batch["image"].to(self.device)
            check_finite(x0, name="training batch x0")
            t = torch.randint(0, self.schedule.num_timesteps, (x0.shape[0],), device=self.device)
            x_t, noise = add_noise_batch(x0, t, self.schedule)

            with torch.autocast(self.device.type, enabled=self.scaler.is_enabled()):
                pred_noise = self.model(x_t, t)
                loss = F.mse_loss(pred_noise, noise)

            self.scaler.scale(loss / accum_steps).backward()
            losses.append(loss.item())  # log the unscaled per-microbatch loss

            is_last_batch = batch_idx == n_batches - 1
            if (batch_idx + 1) % accum_steps == 0 or is_last_batch:
                if self.config.grad_clip_norm is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

        return float(np.mean(losses))

    @torch.no_grad()
    def evaluate(self, val_dataset) -> float:
        """Validation loss averaged over a FIXED grid of timesteps and a
        FIXED seed per timestep, so the metric is comparable across epochs
        and never used to select anything from the official test set."""
        self.model.eval()
        timesteps = np.linspace(0, self.schedule.num_timesteps - 1, self.config.num_val_timesteps, dtype=int)

        all_losses = []
        for i in range(len(val_dataset)):
            x0 = val_dataset[i]["image"].unsqueeze(0).to(self.device)
            for t in timesteps:
                result = corrupt(x0, int(t), self.schedule, seed=self.config.val_seed_base + int(t))
                with torch.autocast(self.device.type, enabled=self.scaler.is_enabled()):
                    pred_noise = self.model(result.x_t, result.t)
                    loss = F.mse_loss(pred_noise, result.noise)
                all_losses.append(loss.item())
        return float(np.mean(all_losses))

    # ------------------------------------------------------------------ #
    def save_checkpoint(self, path: Path, epoch: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy_rng_state": np.random.get_state(),
            "best_val_loss": self.best_val_loss,
            "unet_config": asdict(self.unet_config),
            "training_config": asdict(self.config),
            "param_count": self.param_count,
        }, path)

    def load_checkpoint(self, path: Path) -> int:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if checkpoint.get("cuda_rng_state") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        self.best_val_loss = checkpoint["best_val_loss"]
        self.start_epoch = checkpoint["epoch"] + 1
        return checkpoint["epoch"]

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def generate_qualitative_samples(self, epoch: int, val_dataset) -> None:
        """Fixed validation images, fixed corruption timesteps, fixed
        reverse seed — never cherry-picked — rendered as x0 / x_t / x_hat0
        panels so overfitting/quality can be tracked honestly over epochs."""
        if not self.config.qualitative_sample_ids or not self.config.qualitative_corruption_ts:
            return
        import matplotlib
        matplotlib.use("Agg")  # headless: only ever saves figures, never displays them
        import matplotlib.pyplot as plt

        self.model.eval()
        id_to_index = {image_id: i for i, image_id in enumerate(val_dataset.image_ids)}
        out_dir = self.samples_dir / f"epoch_{epoch:04d}"
        out_dir.mkdir(parents=True, exist_ok=True)

        for image_id in self.config.qualitative_sample_ids:
            if image_id not in id_to_index:
                continue
            x0 = val_dataset[id_to_index[image_id]]["image"].unsqueeze(0).to(self.device)

            fig, axes = plt.subplots(len(self.config.qualitative_corruption_ts), 3, figsize=(9, 3 * len(self.config.qualitative_corruption_ts)))
            axes = np.atleast_2d(axes)
            for row, t in enumerate(self.config.qualitative_corruption_ts):
                forward = corrupt(x0, t, self.schedule, seed=self.config.qualitative_seed)
                num_steps = min(t + 1, self.config.qualitative_reverse_steps)
                reverse = self.sampler.reverse(forward.x_t, t_start=t, seed=self.config.qualitative_seed, num_steps=num_steps)

                _show(axes[row, 0], x0, f"x0 ({image_id})")
                _show(axes[row, 1], forward.x_t, f"x_t (t={t})")
                _show(axes[row, 2], reverse.x_0_hat, "x_hat0")
            fig.tight_layout()
            fig.savefig(out_dir / f"{image_id}.png", dpi=120, bbox_inches="tight")
            plt.close(fig)


def _show(ax, tensor: torch.Tensor, title: str) -> None:
    array = tensor[0].detach().cpu().permute(1, 2, 0).numpy()
    array = np.clip((array + 1.0) / 2.0, 0.0, 1.0)
    ax.imshow(array)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
