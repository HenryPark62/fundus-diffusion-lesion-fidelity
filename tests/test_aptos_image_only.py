"""Leakage-safe group allocation and reproducible prefetched exposure loading."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
import train_aptos_image_only as run


def test_group_split_keeps_neighbors_together_and_balances_images():
    rng = np.random.default_rng(111)
    records = [{"image_id":str(i),"grade":i%5,"phash":str(int(rng.integers(0,2**63)))} for i in range(150)]
    records.append({"image_id":"copy","grade":0,"phash":str(int(records[0]["phash"]) ^ 1)})
    run.split_groups(records)
    assert records[0]["split"] == records[-1]["split"]
    assert records[0]["duplicate_group"] == records[-1]["duplicate_group"]
    val = [r for r in records if r["split"]=="val"]
    assert .07 <= len(val)/len(records) <= .15
    assert {r["grade"] for r in val} == set(range(5))
    same = [{k:v for k,v in r.items() if k not in ("split","duplicate_group")} for r in records]
    run.split_groups(same)
    assert [r["split"] for r in same] == [r["split"] for r in records]


def make_rows(tmp_path):
    rows = []
    for i in range(7):
        a = np.random.default_rng(i).integers(0,256,size=(16,16,3),dtype=np.uint8)
        path = tmp_path / f"{i}.npy"; np.save(path,a)
        rows.append({"cache_path":str(path)})
    return rows


def load_exposures(rows,workers,start,stop):
    kwargs = {"num_workers":workers,"generator":torch.Generator().manual_seed(213)}
    if workers:
        kwargs.update(worker_init_fn=run.worker_init,prefetch_factor=2)
    loader = DataLoader(run.ExposureDataset(rows),batch_size=1,sampler=range(start,stop),**kwargs)
    return list(loader)


def test_prefetch_workers_preserve_images_augmentation_and_model_rng(tmp_path):
    rows = make_rows(tmp_path)
    torch.manual_seed(321); state = torch.get_rng_state().clone()
    sequential = load_exposures(rows,0,0,17)
    prefetched = load_exposures(rows,2,0,17)
    for a,b in zip(sequential,prefetched):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert torch.equal(state,torch.get_rng_state())


def test_resumed_loader_reproduces_exact_next_exposures(tmp_path):
    rows = make_rows(tmp_path)
    continuous = load_exposures(rows,0,0,19)
    resumed = load_exposures(rows,2,8,19)
    for a,b in zip(continuous[8:],resumed):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
