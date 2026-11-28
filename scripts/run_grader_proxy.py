"""Exploratory grading proxy: automated DR grader on original vs A64 reconstructions.

EXPLORATORY AUTOMATED-GRADER PROXY. Not a reader study and not clinical validation.

Modes (run in order; every mode after `plan` verifies plan_hashes.json first):
    plan      write design.json, jobs.jsonl, plan_hashes.json (before any grader output on reconstructions)
    selftest  (a) recompute one frozen A64 job and compare with the saved ring-context crop and full_rgb,
              (b) re-run the grader on IDRiD grading images and compare with its own saved predictions
    run       resumable reconstruction of every job (completion marker = <job_id>.json written last)
    grade     grade original inputs, raw JPEGs, counterfactual inputs and every completed reconstruction
    all       run + grade + analysis (used by the detached launcher)

    PYTHONIOENCODING=utf-8 .venv/Scripts/python scripts/run_grader_proxy.py plan|selftest|run|grade|all

Reconstruction code path is identical to scripts/run_main_evaluation.py (frozen v2 plan):
train.efficient(UNet) + NetworkDenoiser, base_sampler.corrupt(seed=forward_seed),
DDPMSampler / DDIMSampler(eta=0).reverse(x_t, t, reverse_seed, num_steps). Job dicts are copied verbatim
from outputs/main_evaluation/jobs.jsonl.
Read-only inputs: outputs/main_cohort, outputs/main_evaluation.
"""
import _pathfix  # noqa: F401
import argparse, csv, hashlib, json, os, subprocess, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "grader_proxy"
COHORT = ROOT / "outputs" / "main_cohort"
FROZEN = ROOT / "outputs" / "main_evaluation"
# The automated grader is the authors' in-house model (not released). Its weights, its own saved IDRiD
# predictions and its data split are read from the locations in src/utils/paths.py (GRADER_* variables).
# Expected beside the weights: config.json (grader training configuration) and, one folder up,
# summary.json (list of {dataset, accuracy_high, mae_high, qwk_high}); both are only copied into design.json.
from src.utils import paths as paths_cfg  # noqa: E402
GRADER_CKPT = paths_cfg.GRADER_CKPT
GRADER_RUN = GRADER_CKPT.parents[1]
GRADER_PRED_IDRID455 = paths_cfg.GRADER_PREDICTIONS_CSV
GRADER_DATA = paths_cfg.GRADER_DATA_DIR
TIMES = [77, 132, 318, 700]
PRIMARY_T = 318
MEM_FRACTION = 0.25
TOL = 1e-4
CODE_FILES = ["scripts/run_grader_proxy.py", "scripts/analyze_grader_proxy.py",
              "scripts/run_main_evaluation.py", "scripts/train_aptos_image_only.py", "scripts/train_ddr_image_only.py",
              "src/diffusion/base_sampler.py", "src/diffusion/ddpm.py", "src/diffusion/ddim.py",
              "src/diffusion/model_wrapper.py", "src/diffusion/unet.py", "src/diffusion/schedules.py",
              "src/analysis/counterfactual.py", "src/utils/seed.py"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def atomic_json(p, data):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def local(path, folder):
    """Manifests store absolute paths; fall back to the same file name inside this repository's outputs/."""
    p = Path(path)
    return p if p.exists() else folder / p.name


def status(**data):
    atomic_json(OUT / "status.json", {"utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(), **data})


def to_u8(x):
    """[-1, 1] float -> uint8, the exact array the grader sees (also saved as lossless PNG)."""
    return np.clip(np.rint((np.asarray(x, dtype=np.float64) + 1.0) * 127.5), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- plan
def manifest():
    return read(COHORT / "cohort_manifest.json")


def select_jobs():
    jobs = [json.loads(l) for l in (FROZEN / "jobs.jsonl").read_text().splitlines()]
    a64 = [j for j in jobs if j["model"] == "A64" and j["forward_index"] == 0 and j["reverse_seed"] == 20000000]
    primary = [j for j in a64 if j["lesion_id"] is None and j["lambda"] == 1 and j["t"] in TIMES
               and (j["sampler"] == "ddpm" or (j["sampler"] == "ddim" and j["eta"] == 0))]
    lam = [j for j in a64 if j["lesion_id"] is not None and j["first_block"] == "E2" and j["t"] == PRIMARY_T
           and j["sampler"] == "ddpm" and j["lambda"] in (0.5, 1.5)]
    assert len(primary) == 81 * 8 and len({j["image_id"] for j in primary}) == 81, len(primary)
    assert len(lam) == 80 and len({j["image_id"] for j in lam}) == 40, len(lam)
    # E2 lambda=1 job for the same lesion is the same computation as the E1 image-level t=318 DDPM job
    # (same input since lambda1_max_error=0, same forward/reverse seeds); verified in plan.
    e2_l1 = {j["image_id"]: j for j in a64 if j["lesion_id"] is not None and j["first_block"] == "E2"
             and j["t"] == PRIMARY_T and j["sampler"] == "ddpm" and j["lambda"] == 1}
    for j in lam:
        p = next(q for q in primary if q["image_id"] == j["image_id"] and q["t"] == PRIMARY_T and q["sampler"] == "ddpm")
        r = e2_l1[j["image_id"]]
        assert (p["forward_seed"], p["reverse_seed"], p["num_steps"]) == (j["forward_seed"], j["reverse_seed"], j["num_steps"]) \
            == (r["forward_seed"], r["reverse_seed"], r["num_steps"])
    def prio(j):
        # lambda jobs first: the frozen E2 records hold only crops, so these cannot fall back to frozen full_rgb
        if j["lesion_id"] is not None: return (0, 0, j["image_id"], j["lambda"])
        return (1 if (j["t"], j["sampler"]) == (PRIMARY_T, "ddpm") else 2 if j["t"] == PRIMARY_T else 3 + (j["sampler"] == "ddim"),
                j["t"], j["image_id"], 0)
    return sorted(primary + lam, key=prio)


def overlap_check(cohort_ids):
    """Grader training images (APTOS train_1 + valid) vs the 81 IDRiD images, using the diffusion project's
    existing pHash audit of the full official APTOS-train archive (pHash Hamming <= 4 or identifier match)."""
    ex = read(ROOT / "outputs/aptos_image_only_v1/excluded.json")
    kept = list(csv.DictReader((ROOT / "outputs/aptos_image_only_v1/manifest.csv").open(encoding="utf-8-sig")))
    ids = {}
    for name in ("train_1.csv", "valid.csv"):
        ids[name] = {r["id_code"] for r in csv.DictReader((GRADER_DATA / "APTOS" / name).open(encoding="utf-8"))}
    audited = {r["image_id"] for r in kept} | {e["image_id"] for e in ex}
    flagged, per_idrid = [], {}
    for e in ex:
        hits = [m.split(":", 1)[1] for m in e["matches"] if m.startswith("IDRiD:")]
        role = "train" if e["image_id"] in ids["train_1.csv"] else "valid" if e["image_id"] in ids["valid.csv"] else None
        if hits and role:
            flagged.append({"aptos_id": e["image_id"], "grader_role": role, "idrid_matches": hits})
            for h in hits: per_idrid[h] = per_idrid.get(h, 0) + 1
    return {
        "grader_training_source": "APTOS 2019 Blindness Detection official train set (3,662 images); grader split "
                                  "train_1.csv (2,930 rows) for training, valid.csv (366 rows) for checkpoint selection",
        "grader_train_rows": len(ids["train_1.csv"]), "grader_valid_rows": len(ids["valid.csv"]),
        "grader_ids_found_in_official_aptos_train_audit": len((ids["train_1.csv"] | ids["valid.csv"]) & audited),
        "idrid_in_grader_training": False,
        "identifier_overlap": 0,
        "method": "pHash (32x32 DCT, 64-bit) on the diffusion project's 512 FOV canvas, Hamming <= 4, from "
                  "outputs/aptos_image_only_v1/excluded.json (protected set = these 81 IDRiD + 757 DDR images)",
        "grader_training_images_flagged": len(flagged),
        "flagged_idrid_images": sorted(per_idrid), "flag_counts_by_idrid_image": per_idrid,
        "flagged_detail": flagged,
        "interpretation": "APTOS (Aravind, India) and IDRiD (Nanded, India) are different acquisitions; the flags "
                          "cluster on two IDRiD images (IDRiD_09 23x, IDRiD_63 22x) matched by many unrelated APTOS "
                          "images, the pattern of pHash collisions on low-detail fundus images, not of true duplicates. "
                          "Conservatively, a sensitivity analysis excludes all flagged IDRiD images.",
        "all_flagged_in_cohort": all(i in cohort_ids for i in per_idrid),
    }


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "plan_hashes.json").exists():
        print("plan_hashes.json exists; plan is frozen. Delete the folder to re-plan."); return
    assert not (OUT / "grades.csv").exists() and not (OUT / "recon").exists()
    c = manifest()
    images = sorted(i["image_id"] for i in c["images"])
    se = sorted({l["image_id"] for l in c["lesions"] if l["recoverability_eligible"]})
    jobs = select_jobs()
    with (OUT / "jobs.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for j in jobs: f.write(json.dumps(j, sort_keys=True) + "\n")
    ov = overlap_check(set(images))
    gcfg = read(GRADER_CKPT.parent / "config.json")
    gsum = read(GRADER_RUN / "summary.json")
    a64 = next(r for r in read(COHORT / "frozen_models.json") if r["model"] == "A64")
    design = {
        "title": "Exploratory automated-grader proxy for DR grade change after A64 reconstruction",
        "framing": "EXPLORATORY AUTOMATED-GRADER PROXY. Not a reader study, not clinical validation, no ground-truth "
                   "grade is used; endpoints describe agreement of one automated grader with itself on original vs "
                   "reconstructed inputs.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": {"source": "outputs/main_cohort/cohort_manifest.json",
                   "cohort_manifest_sha256": sha(COHORT / "cohort_manifest.json"),
                   "images": images, "n_images": len(images), "se_images": se, "n_se_images": len(se),
                   "input": "512x512 FOV-cropped/padded float32 cache x in [-1,1] (the exact A64 input)"},
        "diffusion_model": {"name": "A64", "path": "outputs/main_cohort/models/A64_best.pt",
                            "sha256": a64["sha256"], "parameters": a64["parameters"]},
        "conditions": {
            "input": "original A64 input (cache x, lambda=1) -> grader. Reference for all change endpoints.",
            "recon": {"times": TIMES, "samplers": ["ddpm", "ddim_eta0"], "forward_index": 0,
                      "reverse_seed": 20000000, "lambda": 1, "num_steps": "min(t+1,100) as in frozen jobs",
                      "jobs": "copied verbatim from frozen jobs.jsonl (E1 image-level jobs)"},
            "raw_jpeg_reference": "original IDRiD JPEG through grader's native pipeline (descriptive only: how the "
                                  "grader sees the image without the diffusion preprocessing)",
            "lambda_secondary": {"images": "40 SE images, one lesion each (frozen E2 mechanistic sample)",
                                 "lambdas": [0.5, 1, 1.5], "t": PRIMARY_T, "sampler": "ddpm",
                                 "inputs": "construct_counterfactual(x, mask, lambda, ring 6px, blend 2px)",
                                 "lambda_1_recon": "identical computation to the E1 t=318 DDPM job (same input, seeds, steps); reused"},
        },
        "grader": {
            "path": str(GRADER_CKPT), "sha256": sha(GRADER_CKPT),
            "source": "in-house grader developed separately (not released): plain cross-entropy "
                      "ConvNeXt-Tiny baseline trained at a single 224 resolution",
            "architecture": "torchvision convnext_tiny (ImageNet-1k init), classifier[2] -> Linear(768,5); 5-class softmax",
            "training_config": gcfg, "selected_epoch": 22, "checkpoint_rule": "earliest minimum internal APTOS-valid MAE",
            "reported_performance": {r["dataset"]: {k: r[k] for k in ("accuracy_high", "mae_high", "qwk_high")} for r in gsum},
            "native_preprocessing": "PIL RGB -> Resize((224,224)) -> Resize((224,224)) (bilinear, aspect not preserved) "
                                    "-> ToTensor -> Normalize(ImageNet mean/std); no crop, no augmentation at eval",
            "applied_here": "reconstruction/input float [-1,1] -> uint8 via rint((x+1)*127.5) clipped (saved as lossless "
                            "PNG) -> grader native preprocessing; identical for input and reconstruction",
            "overlap_check": ov,
            "note": "training code hash differs from the current file (code edited after training); model class and eval "
                    "preprocessing re-implemented here and verified by the selftest against the grader's own saved "
                    "IDRiD predictions",
        },
        "endpoints": {
            "primary": "At t=318 DDPM: proportion of the 81 images whose argmax grade on the reconstruction differs "
                       "from the argmax grade on the original input; image-bootstrap 95% percentile interval",
            "secondary": ["mean |E[grade]_recon - E[grade]_input| (E = probability-weighted grade 0..4)",
                          "mean signed E[grade] change", "mean |P(grade>=2)_recon - P(grade>=2)_input| and signed",
                          "referable-call flip rate (argmax >= 2)", "proportion with |argmax change| >= 2",
                          "grade transition matrix", "all 4 times x both samplers",
                          "subsets: all 81, SE 40, non-SE 41"],
            "sensitivity": "repeat primary/secondary excluding IDRiD images flagged by the pHash overlap check",
            "lambda_secondary": "per SE image, Delta_in = E[grade](input lambda=1.5) - E[grade](input lambda=0.5) and "
                                "Delta_rec likewise on reconstructions; also per-image OLS slope of E[grade] on achieved "
                                "input contrast. Report means with bootstrap CI; the ratio mean(Delta_rec)/mean(Delta_in) "
                                "(grading analogue of S) is reported only if the CI of mean(Delta_in) excludes 0",
            "bootstrap": {"resamples": 20000, "unit": "image", "rng": "numpy default_rng(20261111)", "interval": "percentile 2.5/97.5"},
        },
        "reconstruction_source_rule": (
            "Grader input for each job = recon/<job_id>.png from the recomputation in this folder when its completion "
            "marker exists. For the 648 image-level E1 jobs not yet recomputed, the frozen record of the SAME job_id "
            "stores the full float32 reconstruction (key full_rgb, written by run_main_evaluation.py for forward_index 0); "
            "it is converted with the same to_u8 rule (frozen_png/<job_id>.png) and labelled recon_source=frozen_full_rgb. "
            "Pre-plan dry run: recomputation equals frozen full_rgb bitwise (max abs diff 0.0). The 80 lambda jobs have "
            "no frozen full image and are always recomputed (run first). Final numbers are re-run after all 728 jobs are "
            "recomputed; every recomputed E1 job is compared to frozen full_rgb."),
        "verification": {"selftest": f"one frozen job recomputed; ring_context and full_rgb max abs diff < {TOL}",
                         "per_job": f"every E1 reconstruction compared to frozen full_rgb, every E2 to frozen ring_context; tolerance {TOL}, recorded per job"},
        "runtime": {"memory_fraction": MEM_FRACTION, "batch": 1, "precision": "float32", "torch_threads": 2,
                    "global_seed": 1234},
        "outputs": {"recon": "recon/<job_id>.png (uint8, grader input) + recon/<job_id>.npz (float16 x) + recon/<job_id>.json (completion marker)",
                    "grades": "grades.csv", "analysis": "analysis/grader_proxy.json, analysis/SUMMARY.md"},
    }
    atomic_json(OUT / "design.json", design)
    hashes = {"design.json": sha(OUT / "design.json"), "jobs.jsonl": sha(OUT / "jobs.jsonl"),
              "grader_weights": {"path": str(GRADER_CKPT), "sha256": sha(GRADER_CKPT)},
              "a64_checkpoint": {"path": "outputs/main_cohort/models/A64_best.pt",
                                 "sha256": sha(ROOT / "outputs/main_cohort/models/A64_best.pt")},
              "cohort_manifest": sha(COHORT / "cohort_manifest.json"),
              "frozen_jobs": sha(FROZEN / "jobs.jsonl"),
              "code": {p: sha(ROOT / p) for p in CODE_FILES}}
    assert hashes["a64_checkpoint"]["sha256"] == a64["sha256"]
    atomic_json(OUT / "plan_hashes.json", hashes)
    print(f"plan written: {len(jobs)} jobs, {len(images)} images, {len(se)} SE images, overlap flags {ov['flagged_idrid_images']}")


def verify_plan():
    h = read(OUT / "plan_hashes.json")
    assert sha(OUT / "design.json") == h["design.json"], "design.json changed"
    assert sha(OUT / "jobs.jsonl") == h["jobs.jsonl"], "jobs.jsonl changed"
    assert sha(GRADER_CKPT) == h["grader_weights"]["sha256"], "grader weights changed"
    assert sha(ROOT / h["a64_checkpoint"]["path"]) == h["a64_checkpoint"]["sha256"], "A64 changed"
    assert sha(COHORT / "cohort_manifest.json") == h["cohort_manifest"]
    for p, v in h["code"].items(): assert sha(ROOT / p) == v, f"code changed: {p}"
    return [json.loads(l) for l in (OUT / "jobs.jsonl").read_text().splitlines()]


# ---------------------------------------------------------------- reconstruction
class Recon:
    def __init__(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import train_aptos_image_only as train
        from src.diffusion.base_sampler import corrupt
        from src.diffusion.ddpm import DDPMSampler
        from src.diffusion.ddim import DDIMSampler
        from src.diffusion.model_wrapper import NetworkDenoiser
        self.corrupt, self.DDPM, self.DDIM = corrupt, DDPMSampler, DDIMSampler
        torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(MEM_FRACTION); train.set_global_seed(1234)
        self.schedule = train.build_schedule("linear", num_timesteps=1000, beta_start=.0001, beta_end=.02)
        ck = torch.load(ROOT / "outputs/main_cohort/models/A64_best.pt", map_location="cpu", weights_only=False)
        net = train.efficient(train.UNet(train.UNetConfig(**ck["unet_config"]))).cuda().eval()
        net.load_state_dict(ck["model_state_dict"]); del ck
        a64 = next(r for r in read(COHORT / "frozen_models.json") if r["model"] == "A64")
        self.denoiser = NetworkDenoiser(net, a64["sha256"])
        c = manifest()
        self.images = {i["image_id"]: i for i in c["images"]}
        self.lesions = {l["lesion_id"]: l for l in c["lesions"]}

    def load(self, image_id):
        im = self.images[image_id]
        assert sha(local(im["cache"], COHORT / "inputs")) == im["cache_sha256"]
        with np.load(local(im["cache"], COHORT / "inputs")) as z:
            return z["x"].copy()

    def mask(self, lesion_id):
        l = self.lesions[lesion_id]
        with np.load(local(l["mask_cache"], COHORT / "inputs")) as z:
            return z["mask"].astype(bool)

    def input_for(self, j):
        from src.analysis.counterfactual import construct_counterfactual
        x = self.load(j["image_id"])
        if j["lesion_id"] is not None:
            x, _ = construct_counterfactual(x, self.mask(j["lesion_id"]), j["lambda"], ring_dilation_px=6, blend_width_px=2)
        assert x.dtype == np.float32 and np.isfinite(x).all()
        return x

    def __call__(self, j):
        x = torch.from_numpy(self.input_for(j).copy()).permute(2, 0, 1).unsqueeze(0).cuda()
        sampler = self.DDPM(self.schedule, self.denoiser) if j["sampler"] == "ddpm" else self.DDIM(self.schedule, self.denoiser, eta=j["eta"])
        with torch.inference_mode():
            xt = self.corrupt(x, j["t"], self.schedule, seed=j["forward_seed"]).x_t
            y = sampler.reverse(xt, j["t"], j["reverse_seed"], j["num_steps"]).x_0_hat
            pred = y[0].permute(1, 2, 0).cpu().numpy().copy()
        assert pred.dtype == np.float32 and np.isfinite(pred).all()
        return pred


def frozen_compare(rec, j, pred):
    """Compare with the frozen record of the same job: full_rgb (E1, forward 0) and every *_ring_context crop."""
    base = FROZEN / "records" / j["first_block"] / j["model"] / j["job_id"]
    meta = read(base.with_suffix(".json"))
    assert meta["job"] == j
    out = {"frozen_record": str(base.with_suffix(".npz").relative_to(ROOT))}
    with np.load(base.with_suffix(".npz")) as z:
        if "full_rgb" in z:
            out["full_rgb_max_abs_diff"] = float(np.abs(z["full_rgb"].astype(np.float64) - pred).max())
        diffs = {}
        for m in meta["metrics"]:
            b = m["ring_context_box"]
            diffs[m["lesion_id"]] = float(np.abs(z[m["lesion_id"] + "_ring_context"].astype(np.float64) - pred[b[0]:b[1], b[2]:b[3]]).max())
        out["ring_context_max_abs_diff"] = diffs
    vals = list(out["ring_context_max_abs_diff"].values()) + ([out["full_rgb_max_abs_diff"]] if "full_rgb_max_abs_diff" in out else [])
    out["max_abs_diff"] = max(vals) if vals else None
    out["match"] = bool(vals) and out["max_abs_diff"] < TOL
    return out


def save_png(path, u8):
    tmp = path.with_suffix(".png.tmp")
    Image.fromarray(u8, "RGB").save(tmp, format="PNG")
    os.replace(tmp, path)


def commit(j, pred, cmp, elapsed):
    d = OUT / "recon"; d.mkdir(parents=True, exist_ok=True)
    jid = j["job_id"]
    save_png(d / f"{jid}.png", to_u8(pred))
    tmp = d / f"{jid}.npz.tmp"
    with tmp.open("wb") as f: np.savez_compressed(f, x=pred.astype(np.float16))
    os.replace(tmp, d / f"{jid}.npz")
    atomic_json(d / f"{jid}.json", {"job": j, "png_sha256": sha(d / f"{jid}.png"), "npz_sha256": sha(d / f"{jid}.npz"),
                                    "float32_sha256": hashlib.sha256(pred.tobytes()).hexdigest(),
                                    "frozen_comparison": cmp, "elapsed_seconds": elapsed})


def done(j):
    p = OUT / "recon" / f"{j['job_id']}.json"
    if not p.exists(): return False
    r = read(p)
    assert r["job"] == j, "resume job mismatch"
    assert sha(OUT / "recon" / f"{j['job_id']}.png") == r["png_sha256"], "corrupt png"
    return True


# ---------------------------------------------------------------- grader
class Grader:
    def __init__(self, device="cuda"):
        from torchvision.models import convnext_tiny
        from torchvision import transforms as T
        m = convnext_tiny(weights=None)
        m.classifier[2] = torch.nn.Linear(m.classifier[2].in_features, 5)
        sd = torch.load(GRADER_CKPT, map_location="cpu", weights_only=False)["model"]
        m.load_state_dict({k[len("model."):]: v for k, v in sd.items()})
        self.m = m.to(device).eval(); self.device = device
        # exact copy of CsvMultiResolutionDataset transform for resolutions=(224,), image_size=224
        self.tf = T.Compose([T.Resize((224, 224)), T.Resize((224, 224)), T.ToTensor(),
                             T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])

    @torch.inference_mode()
    def probs(self, image: Image.Image):
        x = self.tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        return torch.softmax(self.m(x).float(), 1)[0].cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------- modes
def selftest():
    jobs = verify_plan()
    res = {"utc": datetime.now(timezone.utc).isoformat()}
    # (a) one frozen job: E1 t=318 DDPM of the first SE image (has both full_rgb and ring_context crops)
    se = read(OUT / "design.json")["cohort"]["se_images"]
    j = next(q for q in jobs if q["image_id"] == se[0] and q["t"] == PRIMARY_T and q["sampler"] == "ddpm" and q["lesion_id"] is None)
    rec = Recon(); t0 = time.monotonic(); pred = rec(j); el = time.monotonic() - t0
    cmp = frozen_compare(rec, j, pred)
    res["reconstruction"] = {"job": j, **cmp, "elapsed_seconds": el, "tolerance": TOL,
                             "peak_cuda_mem_gib": torch.cuda.max_memory_allocated() / 2**30}
    # also one lambda job (E2, ring_context only)
    j2 = next(q for q in jobs if q["lesion_id"] is not None and q["lambda"] == 0.5)
    t0 = time.monotonic(); p2 = rec(j2); el2 = time.monotonic() - t0
    res["reconstruction_lambda_job"] = {"job": j2, **frozen_compare(rec, j2, p2), "elapsed_seconds": el2}
    del rec; torch.cuda.empty_cache()
    # (b) grader fidelity on IDRiD grading images vs the grader's own saved predictions
    g = Grader()
    rows = list(csv.DictReader(GRADER_PRED_IDRID455.open(encoding="utf-8")))[:40]
    diffs, agree = [], 0
    for r in rows:
        p = g.probs(Image.open(GRADER_DATA / "IDRiD" / "Imagenes" / f"{r['image_id']}.jpg"))
        q = np.array([float(r[f"prob_{k}"]) for k in range(5)])
        diffs.append(float(np.abs(p - q).max())); agree += int(p.argmax() == int(r["prediction"]))
    res["grader_fidelity"] = {"n": len(rows), "max_abs_prob_diff": max(diffs), "argmax_agreement": agree,
                              "tolerance": 1e-3, "reference": str(GRADER_PRED_IDRID455)}
    res["passed"] = bool(res["reconstruction"]["match"] and res["reconstruction_lambda_job"]["match"]
                         and max(diffs) < 1e-3 and agree == len(rows))
    atomic_json(OUT / "selftest.json", res)
    print(json.dumps({k: (v if k != "reconstruction" else {kk: v[kk] for kk in ("max_abs_diff", "match", "elapsed_seconds", "peak_cuda_mem_gib")})
                      for k, v in res.items() if k not in ("reconstruction_lambda_job",)}, indent=1, default=str))
    print("lambda job:", res["reconstruction_lambda_job"]["max_abs_diff"], res["reconstruction_lambda_job"]["match"])
    assert res["passed"], "selftest failed"


def run():
    jobs = verify_plan()
    assert read(OUT / "selftest.json")["passed"], "selftest not passed"
    lock = OUT / "run.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    n_done = sum(done(j) for j in jobs); started = time.monotonic(); executed = 0
    try:
        rec = Recon()
        for j in jobs:
            if done(j): continue
            t0 = time.monotonic(); pred = rec(j); el = time.monotonic() - t0
            cmp = frozen_compare(rec, j, pred)
            commit(j, pred, cmp, el); n_done += 1; executed += 1
            rate = (time.monotonic() - started) / executed
            status(state="running", completed=n_done, total=len(jobs), last_job=j["job_id"], last_t=j["t"],
                   last_sampler=j["sampler"], last_match=cmp["match"], seconds_per_job=rate,
                   eta_minutes=rate * (len(jobs) - n_done) / 60)
            if executed % 10 == 0: print(json.dumps({"completed": n_done, "total": len(jobs), "s_per_job": round(rate, 2)}), flush=True)
        status(state="reconstructions_complete", completed=n_done, total=len(jobs))
    except Exception as exc:
        status(state="blocked", completed=n_done, error=repr(exc), traceback=traceback.format_exc()); raise
    finally:
        lock.unlink(missing_ok=True)


def grade():
    jobs = verify_plan()
    design = read(OUT / "design.json")
    g = Grader(); c = manifest()
    images = {i["image_id"]: i for i in c["images"]}
    rows = []
    def add(image_id, condition, img, **kw):
        p = g.probs(img)
        rows.append({"image_id": image_id, "condition": condition, "sampler": kw.get("sampler", ""), "t": kw.get("t", ""),
                     "lambda": kw.get("lam", 1), "lesion_id": kw.get("lesion_id", ""), "job_id": kw.get("job_id", ""),
                     "source": kw.get("source", ""), **{f"p{k}": p[k] for k in range(5)},
                     "pred": int(p.argmax()), "expected": float(np.dot(p, np.arange(5))), "p_referable": float(p[2:].sum())})
    in_dir = OUT / "inputs"; in_dir.mkdir(exist_ok=True)
    from src.analysis.counterfactual import construct_counterfactual
    lesions = {l["lesion_id"]: l for l in c["lesions"]}
    for iid in design["cohort"]["images"]:
        im = images[iid]
        with np.load(local(im["cache"], COHORT / "inputs")) as z: x = z["x"].copy()
        pth = in_dir / f"{iid}_input.png"
        if not pth.exists(): save_png(pth, to_u8(x))
        add(iid, "input", Image.open(pth), source=str(pth.relative_to(ROOT)))
        raw = Path(im["source_path"])
        if raw.exists() and sha(raw) == im["source_sha256"]:
            add(iid, "raw_jpeg", Image.open(raw), source=str(raw))
    for j in jobs:
        if j["lesion_id"] is None: continue
        with np.load(local(images[j["image_id"]]["cache"], COHORT / "inputs")) as z: x = z["x"].copy()
        with np.load(local(lesions[j["lesion_id"]]["mask_cache"], COHORT / "inputs")) as z: mask = z["mask"].astype(bool)
        cf, _ = construct_counterfactual(x, mask, j["lambda"], ring_dilation_px=6, blend_width_px=2)
        pth = in_dir / f"{j['lesion_id']}_lambda{j['lambda']}_input.png"
        if not pth.exists(): save_png(pth, to_u8(cf))
        add(j["image_id"], "cf_input", Image.open(pth), lam=j["lambda"], lesion_id=j["lesion_id"], source=str(pth.relative_to(ROOT)))
    n_missing = 0; n_frozen = 0; fz = OUT / "frozen_png"
    for j in jobs:
        if done(j):
            pth = OUT / "recon" / f"{j['job_id']}.png"; src = "recomputed"
        elif j["first_block"] == "E1" and j["lesion_id"] is None and j["forward_index"] == 0:
            pth = fz / f"{j['job_id']}.png"; src = "frozen_full_rgb"
            if not pth.exists():
                fz.mkdir(exist_ok=True)
                with np.load(FROZEN / "records" / "E1" / j["model"] / f"{j['job_id']}.npz") as z:
                    full = z["full_rgb"]
                assert full.dtype == np.float32 and full.shape == (512, 512, 3)
                save_png(pth, to_u8(full))
            n_frozen += 1
        else:
            n_missing += 1; continue
        add(j["image_id"], "recon", Image.open(pth), sampler="ddpm" if j["sampler"] == "ddpm" else "ddim_eta0", t=j["t"],
            lam=j["lambda"], lesion_id=j["lesion_id"] or "", job_id=j["job_id"], source=str(pth.relative_to(ROOT)))
        rows[-1]["recon_source"] = src
    for r in rows: r.setdefault("recon_source", "")
    tmp = OUT / "grades.csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.replace(tmp, OUT / "grades.csv")
    atomic_json(OUT / "grades_meta.json", {"utc": datetime.now(timezone.utc).isoformat(), "rows": len(rows),
                                           "recon_jobs_graded": len(jobs) - n_missing, "recon_jobs_missing": n_missing,
                                           "recon_from_frozen_full_rgb": n_frozen,
                                           "recon_recomputed": len(jobs) - n_missing - n_frozen,
                                           "grader_sha256": sha(GRADER_CKPT), "grades_sha256": sha(OUT / "grades.csv")})
    print(f"graded {len(rows)} rows; recon from frozen full_rgb {n_frozen}; missing reconstructions {n_missing}")


def all_modes():
    run(); grade()
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_grader_proxy.py")], check=True)
    status(state="finished", analysis="analysis/grader_proxy.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["plan", "selftest", "run", "grade", "all"])
    a = ap.parse_args()
    {"plan": plan, "selftest": selftest, "run": run, "grade": grade, "all": all_modes}[a.mode]()
