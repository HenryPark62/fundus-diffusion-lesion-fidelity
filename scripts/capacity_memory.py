"""Memory-only activation recomputation; parameter/state-dict layout unchanged."""
import torch
from torch.utils.checkpoint import checkpoint
from src.diffusion.unet import ResBlock

def enable_recomputation(model):
    for module in model.modules():
        if isinstance(module, ResBlock):
            forward = module.forward
            def wrapped(*args, _forward=forward, **kwargs):
                if torch.is_grad_enabled():
                    return checkpoint(_forward, *args, use_reentrant=False,
                                      preserve_rng_state=True, **kwargs)
                return _forward(*args, **kwargs)
            module.forward = wrapped
    return model
