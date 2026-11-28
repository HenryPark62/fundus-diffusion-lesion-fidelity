"""Pluggable denoising-network interface.

Samplers depend only on this interface, never on a concrete architecture, so
the underlying network (to be trained in a later phase) can be swapped
without touching sampler code. :class:`IdentityDenoiser` is a no-op
implementation used only for wiring/smoke tests — it does not produce
meaningful reconstructions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class Denoiser(ABC):
    """Predicts the noise component ``epsilon`` added to ``x_0`` to produce
    ``x_t``, given ``x_t`` and timestep ``t``. This is the standard DDPM
    epsilon-prediction parameterization; x0- and v-prediction can be added as
    alternate implementations of this same interface."""

    @abstractmethod
    def predict_noise(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        ...


class NetworkDenoiser(Denoiser):
    """Wraps a trained ``nn.Module`` checkpoint as a :class:`Denoiser`."""

    def __init__(self, network: nn.Module, checkpoint_id: str):
        self.network = network
        self.checkpoint_id = checkpoint_id

    def predict_noise(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.network(x_t, t)

    @classmethod
    def from_checkpoint(cls, network: nn.Module, checkpoint_path: str, checkpoint_id: str, map_location: str = "cpu") -> "NetworkDenoiser":
        state_dict = torch.load(checkpoint_path, map_location=map_location)
        network.load_state_dict(state_dict)
        network.eval()
        return cls(network=network, checkpoint_id=checkpoint_id)


class IdentityDenoiser(Denoiser):
    """Returns zero noise prediction. Wiring/smoke-test placeholder only —
    never use for actual reconstruction or evaluation."""

    checkpoint_id = "identity-stub"

    def predict_noise(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x_t)
