"""Official APTOS image-only training, isolated from every older experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import _pathfix  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from train_ddr_image_only import canvas, phash, duplicate_groups, efficient, digest, write_json
from src.data.augmentation import AugmentationConfig, apply_augmentation
from src.data.preprocessing import PreprocessingConfig
from src.diffusion.training import add_noise_batch
from src.diffusion.schedules import build_schedule
from src.diffusion.unet import UNet, UNetConfig
from src.utils.seed import set_global_seed
from src.utils import paths as paths_cfg

ROOT = Path(__file__).resolve().parents[1]
SOURCE = paths_cfg.APTOS_DIR
OUT = ROOT / "outputs/aptos_image_only_v1"
PLAN = ROOT / "APTOS_IMAGE_ONLY_PLAN.md"  # optional protocol document; hashed into provenance if present
SEED = 1234
MAX_UPDATES = 30000
ACCUM = 4
WORKERS = 2


def split_groups(records):
    """Allocate intact groups toward 10% of the image counts of each grade."""
    groups = duplicate_groups([int(r["phash"]) for r in records])
    histograms = {}
    for group,row in zip(groups,records):
        histograms.setdefault(group,np.zeros(5,dtype=int))[int(row["grade"])] += 1
    target = np.sum(list(histograms.values()),axis=0)*0.1
    rng = np.random.default_rng(SEED)
    keys = list(histograms)
    rng.shuffle(keys)
    keys.sort(key=lambda g:-histograms[g].sum())
    actual = np.zeros(5,dtype=int)
    val_groups = set()
    objective = lambda a: float(np.sum((a-target)**2/(target+1)))
    for group in keys:
        candidate = actual+histograms[group]
        if objective(candidate) < objective(actual):
            val_groups.add(group); actual = candidate
    for group,row in zip(groups,records):
        row["duplicate_group"] = group
        row["split"] = "val" if group in val_groups else "train"
    return histograms


def protected_fingerprints():
    paths = []
    rows = list(csv.DictReader((ROOT / "outputs/data_qc/idrid_ma_manifest.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 81
    paths.extend(("IDRiD",r["image_id"],Path(r["image_path"])) for r in rows)
    for split in ("train","val","test"):
        paths.extend(("DDR",p.stem,p) for p in sorted((paths_cfg.DDR_LESION_DIR / "images" / split).glob("*.jpg")))
    assert len(paths) == 838, f"Expected 81 IDRiD + 757 DDR, found {len(paths)}"
    def fingerprint(item):
        dataset,image_id,path = item
        image,_ = canvas(path)
        return {"dataset":dataset,"image_id":image_id,"path":str(path),"phash":str(phash(image))}
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = []
        for i,record in enumerate(pool.map(fingerprint,paths)):
            result.append(record)
            if (i+1) % 100 == 0:
                write_json(OUT / "status.json",{"state":"fingerprinting_protected_images","processed":i+1,"total":len(paths)})
                print(f"Protected {i+1}/{len(paths)}",flush=True)
    return result


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT / "audit.json").exists():
        print("Prepared audit already exists; preserving frozen split",flush=True)
        return
    archive_audit = json.loads((SOURCE / "_audit/official_archive_audit.json").read_text(encoding="utf-8"))
    assert archive_audit["archive_crc"] == "all_members_passed"
    assert archive_audit["train_images"] == 3662
    rows = list(csv.DictReader((SOURCE / "train.csv").open(encoding="utf-8-sig")))
    assert len(rows) == len({r["id_code"] for r in rows}) == 3662
    assert {r["diagnosis"] for r in rows} == set("01234")
    protected = protected_fingerprints()
    write_json(OUT / "protected_fingerprints.json",protected)
    protected_ids = {r["image_id"] for r in protected}
    cache = OUT / "cache"; cache.mkdir(exist_ok=True)
    def process(row):
        path = SOURCE / "train_images" / (row["id_code"]+".png")
        image,shape = canvas(path)
        image_hash = phash(image)
        matches = [f'{r["dataset"]}:{r["image_id"]}' for r in protected
                   if (image_hash ^ int(r["phash"])).bit_count() <= 4]
        if matches or row["id_code"] in protected_ids:
            return None,{"image_id":row["id_code"],"reason":"conservative_protected_phash_or_identity", "matches":matches}
        target = cache / (row["id_code"]+".npy")
        np.save(target,image,allow_pickle=False)
        return {"image_id":row["id_code"],"grade":int(row["diagnosis"]),"source_path":str(path),
                "source_shape":str(shape),"sha256":digest(path),"phash":str(image_hash),
                "cache_path":str(target),"cache_sha256":digest(target)},None
    records,excluded = [],[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(record,rejected) in enumerate(pool.map(process,rows)):
            if record is not None:records.append(record)
            if rejected is not None:excluded.append(rejected)
            if (i+1) % 100 == 0:
                write_json(OUT / "status.json",{"state":"preparing_aptos","processed":i+1,"total":len(rows)})
                print(f"APTOS {i+1}/{len(rows)}",flush=True)
    assert len(records) >= 2800, "Large exclusion count needs inspection before training"
    histograms = split_groups(records)
    counts = dict(Counter(r["split"] for r in records))
    assert 0.07 <= counts.get("val",0)/len(records) <= 0.15, "Imbalanced group split needs inspection"
    with (OUT / "manifest.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    write_json(OUT / "excluded.json",excluded)
    audit = {"source":str(SOURCE),"source_csv_sha256":digest(SOURCE / "train.csv"),
             "source_archive_sha256":archive_audit["archive_sha256"],"csv_candidates":len(rows),
             "counts":counts,"excluded":len(excluded),"protected_images":len(protected),
             "protected_fingerprints_sha256":digest(OUT / "protected_fingerprints.json"),
             "manifest_sha256":digest(OUT / "manifest.csv"),"seed":SEED,
             "duplicate_groups":len(histograms),"largest_duplicate_group":int(max(h.sum() for h in histograms.values())),
             "grade_counts_by_split":{split:dict(Counter(r["grade"] for r in records if r["split"]==split)) for split in ("train","val")},
             "split":"single image-count-balanced grade-stratified duplicate-group split, target 90/10; not official",
             "preprocessing":asdict(PreprocessingConfig()),"patient_independence":"not established; patient mapping unavailable",
             "test_images_used":False}
    write_json(OUT / "audit.json",audit)
    write_json(OUT / "status.json",{"state":"prepared",**counts})
    print(json.dumps(audit),flush=True)


def verify():
    audit = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))
    assert digest(OUT / "manifest.csv") == audit["manifest_sha256"]
    assert digest(OUT / "protected_fingerprints.json") == audit["protected_fingerprints_sha256"]
    rows = list(csv.DictReader((OUT / "manifest.csv").open(encoding="utf-8")))
    protected = json.loads((OUT / "protected_fingerprints.json").read_text(encoding="utf-8"))
    test_ids = {r["id_code"] for r in csv.DictReader((SOURCE / "test.csv").open(encoding="utf-8-sig"))}
    assert len(rows) == len({r["image_id"] for r in rows})
    assert not ({r["image_id"] for r in rows} & test_ids)
    assert dict(Counter(r["split"] for r in rows)) == audit["counts"]
    groups = duplicate_groups([int(r["phash"]) for r in rows]); group_splits = {}
    for row,group in zip(rows,groups):
        group_splits.setdefault(group,set()).add(row["split"])
        assert all((int(row["phash"]) ^ int(p["phash"])).bit_count()>4 for p in protected)
        image = np.load(row["cache_path"],allow_pickle=False)
        assert image.shape == (512,512,3) and image.dtype == np.uint8
        assert phash(image) == int(row["phash"])
        assert digest(row["cache_path"]) == row["cache_sha256"]
    assert all(len(splits)==1 for splits in group_splits.values())
    assert len(rows)+audit["excluded"] == 3662
    for i in np.random.default_rng(951).choice(len(rows),12,replace=False):
        row = rows[i]
        assert digest(row["source_path"]) == row["sha256"]
        image,_ = canvas(row["source_path"])
        assert np.array_equal(image,np.load(row["cache_path"],allow_pickle=False))
    result = {"passed":True,"manifest_sha256":audit["manifest_sha256"],"counts":audit["counts"],
              "all_cache_hashes_checked":True,"protected_phash_overlap":0,"cross_split_duplicate_groups":0,
              "competition_test_images_used":False}
    write_json(OUT / "release_checks.json",result)
    print(json.dumps(result),flush=True)
    return audit,rows


class ExposureDataset(Dataset):
    """An exposure index fixes image order and augmentation across worker counts/resume."""
    def __init__(self,rows):
        self.rows = rows
        self.current_epoch = None
        self.permutation = None

    def __len__(self):
        return MAX_UPDATES*ACCUM

    def __getitem__(self,exposure):
        epoch,position = divmod(exposure,len(self.rows))
        if epoch != self.current_epoch:
            self.permutation = np.random.default_rng([SEED,epoch]).permutation(len(self.rows))
            self.current_epoch = epoch
        row = self.rows[self.permutation[position]]
        image = np.load(row["cache_path"],allow_pickle=False)
        update,micro = divmod(exposure,ACCUM)
        image,_,_ = apply_augmentation(image,AugmentationConfig(),np.random.default_rng([SEED,update,micro]))
        return torch.from_numpy(image.copy()).permute(2,0,1).float()/127.5-1


def worker_init(_):
    torch.set_num_threads(1)


def train(wait=False):
    audit = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))
    release = json.loads((OUT / "release_checks.json").read_text(encoding="utf-8"))
    assert release["passed"] and release["manifest_sha256"] == audit["manifest_sha256"] == digest(OUT / "manifest.csv")
    assert torch.cuda.is_available(), "CUDA is required for full training"
    provenance = {"runner_sha256":digest(__file__),"helper_sha256":digest(ROOT / "scripts/train_ddr_image_only.py"),
                  "plan_sha256":paths_cfg.digest_if_exists(PLAN, digest),"manifest_sha256":audit["manifest_sha256"],
                  "seed":SEED,"max_update_attempts":MAX_UPDATES,"effective_batch":ACCUM,"num_workers":WORKERS,
                  "torch":torch.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),
                  "initialized_from":"random; no DDR or IDRiD checkpoint","source":"official APTOS competition archive"}
    provenance["module_hashes"] = {name:digest(ROOT / name) for name in
         ("src/diffusion/unet.py","src/diffusion/training.py","src/diffusion/schedules.py",
          "src/data/preprocessing.py","src/data/augmentation.py","src/utils/seed.py")}
    path = OUT / "training_provenance.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == provenance,"Frozen training provenance changed"
    else:write_json(path,provenance)
    while torch.cuda.mem_get_info()[0] < 5*1024**3:
        write_json(OUT / "status.json",{"state":"waiting_for_gpu","free_gib":torch.cuda.mem_get_info()[0]/1024**3})
        if not wait:raise RuntimeError("GPU busy; pass --wait")
        time.sleep(30)
    torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(.25); set_global_seed(SEED)
    config = UNetConfig(image_size=512,base_channels=32,channel_multipliers=(1,2,4),attention_resolutions=(128,),time_embedding_dim=128)
    write_json(OUT / "resolved_config.json",{"model":asdict(config),"preprocessing":audit["preprocessing"],
        "augmentation":asdict(AugmentationConfig()),"training":{"max_update_attempts":MAX_UPDATES,"seed":SEED,
        "microbatch":1,"accumulation":ACCUM,"workers":WORKERS,"prefetch_factor":2,"learning_rate":.0002,
        "weight_decay":0,"grad_clip":1,"amp":True,"lr_schedule":"cosine","checkpoint_every":250,
        "validation_every":1000,"validation_scope":"all validation images","validation_timesteps":[23,132,427,999]},
        "diffusion":{"schedule":"linear","T":1000,"beta_start":.0001,"beta_end":.02},"counts":audit["counts"]})
    model = efficient(UNet(config)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,MAX_UPDATES)
    scaler = torch.amp.GradScaler("cuda")
    schedule = build_schedule("linear",num_timesteps=1000,beta_start=.0001,beta_end=.02)
    rows = list(csv.DictReader((OUT / "manifest.csv").open(encoding="utf-8")))
    training = [r for r in rows if r["split"]=="train"]
    validation = sorted([r for r in rows if r["split"]=="val"],key=lambda r:r["image_id"])
    write_json(OUT / "checkpoint_validation_ids.json",[r["image_id"] for r in validation])
    ckpt_dir = OUT / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)
    start,best,overflow_count = 0,float("inf"),0
    last = ckpt_dir / "last.pt"
    if last.exists():
        state = torch.load(last,map_location="cpu",weights_only=False)
        assert state["manifest_sha256"] == audit["manifest_sha256"]
        model.load_state_dict(state["model_state_dict"]); optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"]); scaler.load_state_dict(state["scaler_state_dict"])
        torch.set_rng_state(state["torch_rng_state"]); torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        start,best,overflow_count = state["update"],state["best_val_loss"],state.get("overflow_count",0)
    def checkpoint(update,path):
        state = {"epoch":update*ACCUM//len(training),"update":update,"model_state_dict":model.state_dict(),
                 "optimizer_state_dict":optimizer.state_dict(),"scheduler_state_dict":scheduler.state_dict(),
                 "scaler_state_dict":scaler.state_dict(),"torch_rng_state":torch.get_rng_state(),
                 "cuda_rng_state":torch.cuda.get_rng_state_all(),"unet_config":asdict(config),
                 "best_val_loss":best,"overflow_count":overflow_count,"manifest_sha256":audit["manifest_sha256"],
                 "training_dataset":"APTOS official image-only v1","param_count":sum(p.numel() for p in model.parameters())}
        temp = path.with_suffix(".tmp"); torch.save(state,temp); temp.replace(path)
    loader = DataLoader(ExposureDataset(training),batch_size=1,sampler=range(start*ACCUM,MAX_UPDATES*ACCUM),
                        num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2,
                        worker_init_fn=worker_init,generator=torch.Generator().manual_seed(SEED+900))
    iterator = iter(loader)
    started = time.time()
    try:
        for update in range(start,MAX_UPDATES):
            model.train(); optimizer.zero_grad(set_to_none=True); loss_value = 0.
            for micro in range(ACCUM):
                x = next(iterator).cuda(non_blocking=True)
                t = torch.randint(0,1000,(1,),device="cuda"); xt,noise = add_noise_batch(x,t,schedule)
                with torch.autocast("cuda",dtype=torch.float16):loss = F.mse_loss(model(xt,t),noise)
                if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
                scaler.scale(loss/ACCUM).backward(); loss_value += loss.item()/ACCUM
            scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            old_scale = scaler.get_scale(); scaler.step(optimizer); scaler.update()
            if scaler.get_scale() >= old_scale:scheduler.step()
            else:overflow_count += 1
            completed = update+1; val_loss = None
            if completed%1000 == 0 or completed==MAX_UPDATES:
                write_json(OUT / "status.json",{"state":"validating","update":completed,"validation_images":len(validation)})
                model.eval(); losses=[]
                with torch.random.fork_rng(devices=[0]),torch.inference_mode():
                    for i,row in enumerate(validation):
                        image = np.load(row["cache_path"],allow_pickle=False)
                        x = torch.from_numpy(image.copy()).permute(2,0,1).float().unsqueeze(0).cuda()/127.5-1
                        for timestep in (23,132,427,999):
                            torch.manual_seed(500000+i*1000+timestep)
                            t = torch.tensor([timestep],device="cuda"); xt,noise = add_noise_batch(x,t,schedule)
                            with torch.autocast("cuda",dtype=torch.float16):losses.append(F.mse_loss(model(xt,t),noise).item())
                val_loss = float(np.mean(losses))
                if not math.isfinite(val_loss):raise RuntimeError("Nonfinite validation loss")
                with (OUT / "validation_history.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps({"update":completed,"val_loss":val_loss,"images":len(validation)})+"\n")
                if val_loss<best:best=val_loss; checkpoint(completed,ckpt_dir / "best.pt")
            if completed==1 or completed%250==0 or completed==MAX_UPDATES:checkpoint(completed,last)
            if completed==start+1 or completed%10==0:
                status = {"state":"training","update":completed,"max_updates":MAX_UPDATES,"train_loss":loss_value,
                          "best_val_loss":best if math.isfinite(best) else None,"validation_loss":val_loss,
                          "elapsed_seconds":time.time()-started,"session_start_update":start,"num_workers":WORKERS,
                          "overflow_count":overflow_count,"peak_allocated_gib":torch.cuda.max_memory_allocated()/1024**3}
                write_json(OUT / "status.json",status); print(json.dumps(status),flush=True)
        write_json(OUT / "status.json",{"state":"training_complete","update":MAX_UPDATES,"best_val_loss":best,"evaluation_state":"not_started"})
    except Exception as exc:
        write_json(OUT / "status.json",{"state":"failed","error":repr(exc),"last_checkpoint":str(last)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("action",choices=["prepare","verify","train","pipeline"])
    parser.add_argument("--wait",action="store_true"); args = parser.parse_args()
    try:
        if args.action in ("prepare","pipeline"):prepare()
        if args.action in ("verify","pipeline"):verify()
        if args.action in ("train","pipeline"):train(args.wait)
    except Exception as exc:
        write_json(OUT / "status.json",{"state":"failed","error":repr(exc)})
        raise
