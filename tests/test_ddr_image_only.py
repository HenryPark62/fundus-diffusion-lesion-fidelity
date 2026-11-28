"""Engineering checks for the separate DDR expansion experiment."""
import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("ddr_runner", ROOT / "scripts/train_ddr_image_only.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_duplicate_groups_keep_four_bit_neighbors_together():
    # One flipped bit in each of four different buckets still must be found.
    close = (1 << 0) | (1 << 13) | (1 << 26) | (1 << 39)
    hashes = [0, close, (1 << 64)-1, ((1 << 64)-1) ^ 1]
    groups = runner.duplicate_groups(hashes)
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    assert groups[0] != groups[2]


def test_sdpa_preserves_attention_outputs_and_gradients():
    torch.set_num_threads(2)
    torch.manual_seed(4)
    explicit = runner.SelfAttentionBlock(8, 4).double()
    efficient = runner.efficient(copy.deepcopy(explicit))
    x = torch.randn(2,8,5,5,dtype=torch.double,requires_grad=True)
    y = x.detach().clone().requires_grad_()
    out1, out2 = explicit(x), efficient(y)
    torch.testing.assert_close(out1,out2,rtol=1e-10,atol=1e-10)
    out1.square().mean().backward(); out2.square().mean().backward()
    torch.testing.assert_close(x.grad,y.grad,rtol=1e-9,atol=1e-10)
    for p,q in zip(explicit.parameters(),efficient.parameters()):
        torch.testing.assert_close(p.grad,q.grad,rtol=1e-9,atol=1e-10)


def test_compatible_checkpoint_and_optimizer_resume(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(12)
    cfg = runner.UNetConfig(image_size=16,base_channels=8,channel_multipliers=(1,2),
                           num_res_blocks=1,attention_resolutions=(8,),num_groups=4,
                           time_embedding_dim=16,dropout=0)
    model = runner.efficient(runner.UNet(cfg))
    optimizer = torch.optim.AdamW(model.parameters(),lr=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,10)
    x,t = torch.randn(1,3,16,16),torch.tensor([132])
    def step(m,o,s):
        o.zero_grad(); m(x,t).square().mean().backward(); o.step(); s.step()
    step(model,optimizer,scheduler)
    path = tmp_path / "checkpoint.pt"
    torch.save({"model_state_dict":model.state_dict(),"optimizer_state_dict":optimizer.state_dict(),
                "scheduler_state_dict":scheduler.state_dict()},path)
    state = torch.load(path,weights_only=False)
    restored = runner.efficient(runner.UNet(cfg))
    restored.load_state_dict(state["model_state_dict"],strict=True)
    opt2 = torch.optim.AdamW(restored.parameters(),lr=2e-4)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2,10)
    opt2.load_state_dict(state["optimizer_state_dict"]); sch2.load_state_dict(state["scheduler_state_dict"])
    step(model,optimizer,scheduler); step(restored,opt2,sch2)
    for p,q in zip(model.parameters(),restored.parameters()):
        torch.testing.assert_close(p,q,rtol=0,atol=0)
    # Original explicit-attention architecture can strictly load the new weights.
    original = runner.UNet(cfg); original.load_state_dict(restored.state_dict(),strict=True)
    torch.testing.assert_close(original(x,t),restored(x,t),rtol=1e-5,atol=1e-6)


def test_permutations_cover_every_image_before_repeating():
    n = 31
    seen = []
    for update in range(8):
        for micro in range(4):
            exposure = update*4+micro
            epoch,position = divmod(exposure,n)
            seen.append(np.random.default_rng([runner.SEED,epoch]).permutation(n)[position])
    assert len(set(seen[:n])) == n
