"""Isolated DDR image-only expansion experiment: prepare, train, or smoke test.

Code release note: the paper uses only the helper functions of this module (canvas, phash,
duplicate_groups, efficient, digest, write_json), imported by the APTOS training and evaluation
scripts. Its own prepare/train modes belong to an earlier experiment that is not reported.

No lesion masks or IDRiD pixels enter optimization/checkpoint selection.
The old model and its experiment files are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
import types
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import _pathfix  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.fft import dctn

from src.data.augmentation import AugmentationConfig, apply_augmentation
from src.data.preprocessing import PreprocessingConfig, compute_geometry, render_image_canvas
from src.diffusion.schedules import build_schedule
from src.diffusion.training import add_noise_batch
from src.diffusion.unet import UNet, UNetConfig, SelfAttentionBlock
from src.utils.seed import set_global_seed
from src.utils import paths

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/ddr_image_only_v1"
SOURCE = paths.DDR_GRADING_DIR
PRE = PreprocessingConfig()
SEED = 1234
MAX_UPDATES = 30000
ACCUM = 4


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def canvas(path):
    with Image.open(path) as im:
        raw = np.array(im.convert("RGB"))
    return render_image_canvas(raw, compute_geometry(raw, PRE), PRE), raw.shape[:2]


def phash(arr):
    small = np.asarray(Image.fromarray(arr).convert("L").resize((32, 32)), dtype=float)
    coeff = dctn(small, norm="ortho")[:8, :8].ravel()
    bits = coeff > np.median(coeff[1:])
    return sum(int(v) << i for i, v in enumerate(bits))


def duplicate_groups(hashes, threshold=4):
    """Pigeonhole buckets find all <=4-bit neighbors; union whole groups."""
    parents = list(range(len(hashes)))
    buckets = {}
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for i, h in enumerate(hashes):
        candidates = set()
        keys = [(part, (h >> start) & ((1 << width) - 1))
                for part, (start, width) in enumerate([(0,13),(13,13),(26,13),(39,13),(52,12)])]
        for key in keys:
            candidates.update(buckets.get(key, []))
        for j in candidates:
            if (h ^ hashes[j]).bit_count() <= threshold:
                parents[find(i)] = find(j)
        for key in keys:
            buckets.setdefault(key, []).append(i)
    return [find(i) for i in range(len(hashes))]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "audit.json").exists():
        raise RuntimeError("Prepared audit already exists; inspect it instead of overwriting a frozen split.")
    rows = list(csv.DictReader((SOURCE / "DR_grading.csv").open(encoding="utf-8-sig")))
    ids = [Path(r["id_code"]).stem for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate CSV identifiers")
    protected = []
    idrid_rows = list(csv.DictReader((ROOT / "outputs/data_qc/idrid_ma_manifest.csv").open(encoding="utf-8-sig")))
    for row in idrid_rows:
        a, _ = canvas(row["image_path"])
        protected.append((row["image_id"], phash(a)))
    ddr_test = list((paths.DDR_LESION_DIR / "images/test").glob("*"))
    for path in ddr_test:
        if path.is_file():
            a, _ = canvas(path)
            protected.append((path.stem, phash(a)))
    protected_ids = {name for name, _ in protected}
    cache = OUT / "cache"
    cache.mkdir(exist_ok=True)
    records, excluded, dimensions = [], [], Counter()
    for i, row in enumerate(rows):
        image_id = Path(row["id_code"]).stem
        path = SOURCE / "DR_grading/DR_grading" / (image_id + ".jpg")
        try:
            a, shape = canvas(path)
            dimensions[str(shape)] += 1
            h = phash(a)
            matches = [name for name, hp in protected if (h ^ hp).bit_count() <= 4]
            if image_id in protected_ids or matches:
                excluded.append({"image_id":image_id,"reason":"protected_identity_or_phash_le4", "matches":matches})
                continue
            target = cache / (image_id + ".npy")
            np.save(target, a, allow_pickle=False)
            records.append({"image_id":image_id,"grade":int(row["diagnosis"]),
                            "source_path":str(path),"sha256":digest(path),"phash":str(h),"cache_path":str(target)})
        except (OSError, ValueError) as exc:
            excluded.append({"image_id":image_id,"reason":"decode_or_missing", "detail":str(exc)})
        if (i + 1) % 250 == 0:
            write_json(OUT / "status.json", {"state":"preparing","processed":i+1,"total":len(rows)})
            print(f"Prepared {i+1}/{len(rows)}", flush=True)
    if not records:
        write_json(OUT / "excluded.json", excluded)
        raise RuntimeError("No eligible images; inspect excluded.json")
    groups = duplicate_groups([int(r["phash"]) for r in records])
    members = {}
    for i, group in enumerate(groups):
        members.setdefault(group, []).append(i)
    rng = np.random.default_rng(SEED)
    by_grade = {}
    for group, indices in members.items():
        grade = max(records[i]["grade"] for i in indices)
        by_grade.setdefault(grade, []).append(group)
    val_groups = set()
    for grade, values in sorted(by_grade.items()):
        values = sorted(values)
        rng.shuffle(values)
        val_groups.update(values[:max(1, round(len(values)*0.1))])
    for i, r in enumerate(records):
        r["duplicate_group"] = groups[i]
        r["split"] = "val" if groups[i] in val_groups else "train"
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    write_json(OUT / "excluded.json", excluded)
    listed = set(ids)
    extra = sorted(p.name for p in (SOURCE / "DR_grading/DR_grading").glob("*.jpg") if p.stem not in listed)
    audit = {"csv_rows":len(rows),"source_dimensions":dict(dimensions),"extra_unlisted_files":extra,
             "counts":dict(Counter(r["split"] for r in records)),"excluded":len(excluded),
             "duplicate_groups":len(members),"protected_images":len(protected),
             "split":"new seeded grade-stratified duplicate-group 90/10; not official; no patient mapping",
             "manifest_sha256":digest(OUT / "manifest.csv"),"source_csv_sha256":digest(SOURCE / "DR_grading.csv"),
             "preprocessing":asdict(PRE),"script_sha256":digest(__file__)}
    write_json(OUT / "audit.json", audit)
    write_json(OUT / "status.json", {"state":"prepared", **audit["counts"]})
    print(json.dumps(audit), flush=True)


def sdpa_forward(self, x):
    b,c,h,w = x.shape
    qkv = self.qkv(self.norm(x)).reshape(b,3,c,h*w).permute(1,0,3,2)
    q,k,v = [qkv[i].unsqueeze(1).contiguous() for i in range(3)]
    if x.is_cuda:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            out = F.scaled_dot_product_attention(q,k,v,dropout_p=0.0,scale=self.scale)
    else:
        out = F.scaled_dot_product_attention(q,k,v,dropout_p=0.0,scale=self.scale)
    return x + self.proj(out.squeeze(1).permute(0,2,1).reshape(b,c,h,w))


def efficient(model):
    for module in model.modules():
        if isinstance(module, SelfAttentionBlock):
            module.forward = types.MethodType(sdpa_forward, module)
    return model


def verify_prepared():
    """Release checks on the actual prepared data, independent of CSV writing."""
    audit = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))
    assert digest(OUT / "manifest.csv") == audit["manifest_sha256"]
    rows = list(csv.DictReader((OUT / "manifest.csv").open(encoding="utf-8")))
    assert len(rows) > 8000, "Unexpectedly small DDR pool; inspect exclusions"
    assert len({r["image_id"] for r in rows}) == len(rows)
    groups = duplicate_groups([int(r["phash"]) for r in rows])
    group_splits = {}
    for group,row in zip(groups,rows):
        group_splits.setdefault(group,set()).add(row["split"])
    assert all(len(v) == 1 for v in group_splits.values()), "Near duplicates cross the split"
    assert dict(Counter(r["split"] for r in rows)) == audit["counts"]
    excluded = json.loads((OUT / "excluded.json").read_text(encoding="utf-8"))
    assert len(rows)+len(excluded) == audit["csv_rows"]
    assert not ({r["image_id"] for r in rows} & {r["image_id"] for r in excluded})
    for row in rows:
        # Reading the header via mmap verifies shape/dtype without loading all caches into RAM.
        a = np.load(row["cache_path"],allow_pickle=False,mmap_mode="r")
        assert a.shape == (512,512,3) and a.dtype == np.uint8
    indices = np.random.default_rng(951).choice(len(rows),12,replace=False)
    for i in indices:
        row = rows[i]
        assert digest(row["source_path"]) == row["sha256"]
        rendered,_ = canvas(row["source_path"])
        assert np.array_equal(rendered,np.load(row["cache_path"],allow_pickle=False))
    result = {"passed":True,"manifest_sha256":audit["manifest_sha256"],
              "images":len(rows),"cache_headers_checked":len(rows),"source_and_render_checks":len(indices),
              "duplicate_groups_disjoint":True,"counts":audit["counts"]}
    write_json(OUT / "release_checks.json",result)
    print(json.dumps(result),flush=True)
    return result


def batch(row, update, micro, device, augment=True):
    a = np.load(row["cache_path"], allow_pickle=False)
    if augment:
        a, _, _ = apply_augmentation(a, AugmentationConfig(), np.random.default_rng([SEED,update,micro]))
    return torch.from_numpy(a.copy()).permute(2,0,1).float().unsqueeze(0).to(device)/127.5-1


def train(wait=False):
    audit = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))
    if digest(OUT / "manifest.csv") != audit["manifest_sha256"]:
        raise RuntimeError("Manifest changed after audit")
    release = json.loads((OUT / "release_checks.json").read_text(encoding="utf-8"))
    if not release["passed"] or release["manifest_sha256"] != audit["manifest_sha256"]:
        raise RuntimeError("Prepared dataset has not passed release checks")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the full run")
    provenance = {"script_sha256":digest(__file__),"plan_sha256":paths.digest_if_exists(ROOT / "DDR_IMAGE_ONLY_PLAN.md", digest),
                  "manifest_sha256":audit["manifest_sha256"],"seed":SEED,"max_update_attempts":MAX_UPDATES,
                  "effective_batch":ACCUM,"torch":torch.__version__,"cuda":torch.version.cuda,
                  "gpu":torch.cuda.get_device_name(0),"source_is_resized_derivative":True}
    provenance_path = OUT / "training_provenance.json"
    if provenance_path.exists():
        old = json.loads(provenance_path.read_text(encoding="utf-8"))
        if old != provenance:
            raise RuntimeError("Training code/plan/environment changed; use a separately versioned run")
    else:
        write_json(provenance_path,provenance)
    while True:
        free,total = torch.cuda.mem_get_info()
        if free >= 5 * 1024**3:
            break
        write_json(OUT / "status.json", {"state":"waiting_for_gpu","free_gib":free/1024**3,"required_gib":5})
        if not wait:
            raise RuntimeError("GPU busy; use --wait to queue")
        time.sleep(30)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.25)
    set_global_seed(SEED)
    cfg = UNetConfig(image_size=512,base_channels=32,channel_multipliers=(1,2,4),
                     attention_resolutions=(128,),time_embedding_dim=128)
    model = efficient(UNet(cfg)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,MAX_UPDATES)
    scaler = torch.amp.GradScaler("cuda")
    schedule = build_schedule("linear",num_timesteps=1000,beta_start=1e-4,beta_end=.02)
    rows = list(csv.DictReader((OUT / "manifest.csv").open(encoding="utf-8")))
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    # A fixed, grade-stratified subset selects checkpoints without any IDRiD outcomes.
    val_rows.sort(key=lambda r: hashlib.sha256(("val:"+r["image_id"]).encode()).hexdigest())
    validation = []
    for grade in range(5):
        pool = [r for r in val_rows if int(r["grade"]) == grade]
        validation.extend(pool[:max(1,round(128*len(pool)/len(val_rows)))])
    write_json(OUT / "checkpoint_validation_ids.json",[r["image_id"] for r in validation])
    ckpt_dir = OUT / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)
    start, best = 0, float("inf")
    last = ckpt_dir / "last.pt"
    if last.exists():
        state = torch.load(last,map_location="cpu",weights_only=False)
        if state["manifest_sha256"] != audit["manifest_sha256"]:
            raise RuntimeError("Checkpoint/manifest mismatch")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        start,best = state["update"],state["best_val_loss"]
    def checkpoint(update, path):
        state = {"epoch":math.floor(update*ACCUM/len(train_rows)),"update":update,
                 "model_state_dict":model.state_dict(),"optimizer_state_dict":optimizer.state_dict(),
                 "scheduler_state_dict":scheduler.state_dict(),"scaler_state_dict":scaler.state_dict(),
                 "torch_rng_state":torch.get_rng_state(),"cuda_rng_state":torch.cuda.get_rng_state_all(),
                 "unet_config":asdict(cfg),"best_val_loss":best,"param_count":sum(p.numel() for p in model.parameters()),
                 "manifest_sha256":audit["manifest_sha256"],"training_dataset":"DDR image-only v1"}
        temp = path.with_suffix(".tmp"); torch.save(state,temp); temp.replace(path)
    started = time.time()
    try:
        for update in range(start, MAX_UPDATES):
            model.train(); optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            # Seeded epoch permutations visit all training images before reshuffling.
            for micro in range(ACCUM):
                exposure = update*ACCUM+micro
                epoch, position = divmod(exposure,len(train_rows))
                permutation = np.random.default_rng([SEED,epoch]).permutation(len(train_rows))
                x = batch(train_rows[permutation[position]],update,micro,"cuda")
                t = torch.randint(0,1000,(1,),device="cuda")
                xt,noise = add_noise_batch(x,t,schedule)
                with torch.autocast("cuda",dtype=torch.float16):
                    loss = F.mse_loss(model(xt,t),noise)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                scaler.scale(loss/ACCUM).backward(); loss_value += loss.item()/ACCUM
            scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scale_before = scaler.get_scale()
            scaler.step(optimizer); scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
            completed = update+1
            val_loss = None
            if completed % 1000 == 0 or completed == MAX_UPDATES:
                model.eval(); losses = []
                with torch.random.fork_rng(devices=[0]), torch.inference_mode():
                    for i,row in enumerate(validation):
                        x = batch(row,0,0,"cuda",False)
                        for timestep in (23,132,427,999):
                            torch.manual_seed(500000+i*1000+timestep)
                            t = torch.tensor([timestep],device="cuda")
                            xt,noise = add_noise_batch(x,t,schedule)
                            with torch.autocast("cuda",dtype=torch.float16):
                                losses.append(F.mse_loss(model(xt,t),noise).item())
                val_loss = float(np.mean(losses))
                if not math.isfinite(val_loss):
                    raise RuntimeError("Nonfinite validation loss")
                if val_loss < best:
                    best = val_loss; checkpoint(completed,ckpt_dir / "best.pt")
            if completed % 250 == 0 or completed == MAX_UPDATES:
                checkpoint(completed,last)
            if completed % 10 == 0 or completed == start+1:
                status = {"state":"training","update":completed,"max_updates":MAX_UPDATES,
                          "train_loss":loss_value,"best_val_loss":best if math.isfinite(best) else None,
                          "elapsed_seconds":time.time()-started,"validation_loss":val_loss,
                          "peak_allocated_gib":torch.cuda.max_memory_allocated()/1024**3}
                write_json(OUT / "status.json",status)
                print(json.dumps(status),flush=True)
        write_json(OUT / "status.json", {"state":"training_complete","update":MAX_UPDATES,"best_val_loss":best,
                                         "evaluation_state":"not_started"})
    except Exception as exc:
        write_json(OUT / "status.json", {"state":"failed","error":repr(exc),"last_completed_checkpoint":str(last)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","verify","train"])
    parser.add_argument("--wait",action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "verify":
        verify_prepared()
    else:
        train(args.wait)
