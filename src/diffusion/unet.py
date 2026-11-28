"""Conventional DDPM epsilon-predictor U-Net (Ho et al., 2020 style):
sinusoidal timestep embedding, GroupNorm/SiLU residual blocks, optional
self-attention at configured resolutions, strided-conv down / nearest-
upsample-conv up, skip connections. Not a novel architecture — a compact,
configuration-driven implementation sized for a small dataset (see
:class:`UNetConfig` and ``configs/diffusion/unet_phase0b.yaml``).

Conforms to :class:`~src.diffusion.model_wrapper.Denoiser` via
``forward(x_t, t) -> predicted_noise`` (the exact signature
:class:`~src.diffusion.model_wrapper.NetworkDenoiser` expects), so it plugs
into the existing sampler interface unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class UNetConfig:
    image_size: int = 256
    in_channels: int = 3
    out_channels: int = 3
    base_channels: int = 64
    channel_multipliers: tuple[int, ...] = (1, 2, 2, 4)
    num_res_blocks: int = 2
    attention_resolutions: tuple[int, ...] = (16,)
    """Spatial resolutions (in pixels, at the U-Net's internal downsampled
    scale) at which to apply self-attention blocks."""
    dropout: float = 0.1
    num_groups: int = 32
    time_embedding_dim: int = 256

    def __post_init__(self):
        if self.base_channels % self.num_groups != 0:
            raise ValueError(
                f"base_channels ({self.base_channels}) must be divisible by "
                f"num_groups ({self.num_groups}) for GroupNorm"
            )


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float()[:, None] * freqs[None, :]
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            embedding = F.pad(embedding, (0, 1))
        return embedding


class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, num_groups: int, dropout: float):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_emb_dim, out_channels)
        self.norm2 = nn.GroupNorm(num_groups, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(time_emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttentionBlock(nn.Module):
    def __init__(self, channels: int, num_groups: int):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.scale = channels ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).permute(1, 0, 3, 2)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (b, hw, c)
        attn = torch.softmax((q @ k.transpose(-1, -2)) * self.scale, dim=-1)
        out = (attn @ v).permute(0, 2, 1).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, config: UNetConfig):
        super().__init__()
        self.config = config
        time_dim = config.base_channels * 4

        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(config.time_embedding_dim),
            nn.Linear(config.time_embedding_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.in_conv = nn.Conv2d(config.in_channels, config.base_channels, kernel_size=3, padding=1)

        # --- down path ---
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        channels = [config.base_channels]
        ch = config.base_channels
        resolution = config.image_size
        for level, mult in enumerate(config.channel_multipliers):
            out_ch = config.base_channels * mult
            for _ in range(config.num_res_blocks):
                block = nn.ModuleDict({
                    "res": ResBlock(ch, out_ch, time_dim, config.num_groups, config.dropout),
                    "attn": SelfAttentionBlock(out_ch, config.num_groups) if resolution in config.attention_resolutions else nn.Identity(),
                })
                self.down_blocks.append(block)
                ch = out_ch
                channels.append(ch)
            if level != len(config.channel_multipliers) - 1:
                self.downsamples.append(Downsample(ch))
                channels.append(ch)
                resolution //= 2
            else:
                self.downsamples.append(nn.Identity())

        # --- middle ---
        self.mid_res1 = ResBlock(ch, ch, time_dim, config.num_groups, config.dropout)
        self.mid_attn = SelfAttentionBlock(ch, config.num_groups)
        self.mid_res2 = ResBlock(ch, ch, time_dim, config.num_groups, config.dropout)

        # --- up path ---
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for level, mult in reversed(list(enumerate(config.channel_multipliers))):
            out_ch = config.base_channels * mult
            for _ in range(config.num_res_blocks + 1):
                skip_ch = channels.pop()
                block = nn.ModuleDict({
                    "res": ResBlock(ch + skip_ch, out_ch, time_dim, config.num_groups, config.dropout),
                    "attn": SelfAttentionBlock(out_ch, config.num_groups) if resolution in config.attention_resolutions else nn.Identity(),
                })
                self.up_blocks.append(block)
                ch = out_ch
            if level != 0:
                self.upsamples.append(Upsample(ch))
                resolution *= 2
            else:
                self.upsamples.append(nn.Identity())

        self.out_norm = nn.GroupNorm(config.num_groups, ch)
        self.out_conv = nn.Conv2d(ch, config.out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        time_emb = self.time_embedding(t)
        h = self.in_conv(x)
        skips = [h]

        block_idx = 0
        for level, mult in enumerate(self.config.channel_multipliers):
            for _ in range(self.config.num_res_blocks):
                block = self.down_blocks[block_idx]
                block_idx += 1
                h = block["res"](h, time_emb)
                h = block["attn"](h)
                skips.append(h)
            h = self.downsamples[level](h)
            if not isinstance(self.downsamples[level], nn.Identity):
                skips.append(h)

        h = self.mid_res1(h, time_emb)
        h = self.mid_attn(h)
        h = self.mid_res2(h, time_emb)

        block_idx = 0
        for i, (level, mult) in enumerate(reversed(list(enumerate(self.config.channel_multipliers)))):
            for _ in range(self.config.num_res_blocks + 1):
                block = self.up_blocks[block_idx]
                block_idx += 1
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                h = block["res"](h, time_emb)
                h = block["attn"](h)
            h = self.upsamples[i](h)

        return self.out_conv(F.silu(self.out_norm(h)))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
