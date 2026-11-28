import torch

from src.diffusion.unet import UNet, UNetConfig, count_parameters


def _tiny_config(**overrides) -> UNetConfig:
    defaults = dict(
        image_size=32, in_channels=3, out_channels=3, base_channels=16,
        channel_multipliers=(1, 2), num_res_blocks=1, attention_resolutions=(16,),
        dropout=0.0, num_groups=8, time_embedding_dim=32,
    )
    defaults.update(overrides)
    return UNetConfig(**defaults)


def test_unet_output_shape_matches_input():
    model = UNet(_tiny_config())
    x = torch.randn(2, 3, 32, 32)
    t = torch.randint(0, 1000, (2,))
    out = model(x, t)
    assert out.shape == x.shape


def test_unet_output_is_finite():
    model = UNet(_tiny_config())
    x = torch.randn(2, 3, 32, 32)
    t = torch.randint(0, 1000, (2,))
    out = model(x, t)
    assert torch.isfinite(out).all()


def test_unet_handles_batch_size_one():
    model = UNet(_tiny_config())
    x = torch.randn(1, 3, 32, 32)
    t = torch.randint(0, 1000, (1,))
    out = model(x, t)
    assert out.shape == (1, 3, 32, 32)


def test_unet_without_attention_still_works():
    model = UNet(_tiny_config(attention_resolutions=()))
    x = torch.randn(2, 3, 32, 32)
    t = torch.randint(0, 1000, (2,))
    out = model(x, t)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_unet_backward_pass_produces_gradients():
    model = UNet(_tiny_config())
    x = torch.randn(2, 3, 32, 32)
    t = torch.randint(0, 1000, (2,))
    out = model(x, t)
    loss = (out ** 2).mean()
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(g == g for g in grad_norms)  # no NaNs


def test_count_parameters_is_positive_and_matches_manual_sum():
    model = UNet(_tiny_config())
    manual = sum(p.numel() for p in model.parameters())
    assert count_parameters(model) == manual
    assert count_parameters(model) > 0


def test_larger_config_has_more_parameters_than_smaller():
    small = count_parameters(UNet(_tiny_config(base_channels=8, num_groups=8)))
    large = count_parameters(UNet(_tiny_config(base_channels=32, num_groups=8)))
    assert large > small


def test_time_embedding_differs_across_timesteps():
    """Different timesteps must produce different model outputs for the
    same x — otherwise the model cannot condition on t at all."""
    model = UNet(_tiny_config())
    model.eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out_t0 = model(x, torch.tensor([0]))
        out_t500 = model(x, torch.tensor([500]))
    assert not torch.equal(out_t0, out_t500)
