"""Grading proxy, Amendment 01 (POST HOC): t = 0 reconstruction noise floor.

Added after seeing interim results. Does not modify design.json, jobs.jsonl, plan_hashes.json, the primary
endpoint, or the two plan-hashed scripts (the running main process re-verifies their sha256 before grading).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python scripts/run_grader_proxy_t0.py plan|selftest|grade|after-main

plan        write amendment_01.json, amendment_01_jobs.jsonl, amendment_01_hashes.json (before any grading of t=0)
selftest    recompute one frozen t=0 job per sampler (memory fraction 0.2) and compare with frozen full_rgb
grade       grade the 162 t=0 reconstructions -> grades_amendment_01.csv (source rule of design.json)
after-main  wait for the main runner (PID in status.json) to exit, then grade + amendment analysis
"""
import _pathfix  # noqa: F401
import csv, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_grader_proxy as M  # read-only reuse; this file is not modified

ROOT, OUT, FROZEN = M.ROOT, M.OUT, M.FROZEN
AMD = OUT / "amendment_01.json"
JOBS = OUT / "amendment_01_jobs.jsonl"
HASHES = OUT / "amendment_01_hashes.json"
GRADES = OUT / "grades_amendment_01.csv"
MEM = 0.2
CODE = ["scripts/run_grader_proxy_t0.py", "scripts/analyze_grader_proxy_t0.py"]


def select():
    jobs = [json.loads(l) for l in (FROZEN / "jobs.jsonl").read_text().splitlines()]
    sel = [j for j in jobs if j["model"] == "A64" and j["t"] == 0 and j["lesion_id"] is None and j["lambda"] == 1
           and j["forward_index"] == 0 and j["reverse_seed"] == 20000000
           and (j["sampler"] == "ddpm" or (j["sampler"] == "ddim" and j["eta"] == 0))]
    assert len(sel) == 162 and len({j["image_id"] for j in sel}) == 81 and all(j["num_steps"] == 1 and j["first_block"] == "E1" for j in sel)
    return sorted(sel, key=lambda j: (j["sampler"], j["image_id"]))


def frozen_full(j):
    with np.load(FROZEN / "records" / "E1" / "A64" / f"{j['job_id']}.npz") as z:
        return z["full_rgb"].copy() if "full_rgb" in z else None


def plan():
    if HASHES.exists():
        print("amendment_01_hashes.json exists; amendment frozen"); return
    assert not GRADES.exists()
    jobs = select()
    have = sum(frozen_full(j) is not None for j in jobs)
    with JOBS.open("w", encoding="utf-8", newline="\n") as f:
        for j in jobs: f.write(json.dumps(j, sort_keys=True) + "\n")
    amd = {
        "amendment": "01",
        "status": "POST HOC protocol amendment (approved by the authors)",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "added_after_interim_results": True,
        "reason": ("Interim results showed the grader changes its argmax grade even for near-identity inputs "
                   "(33% at t=77 DDPM; 21% between original JPEG and the 512 cache). Without a reconstruction noise "
                   "floor the t=318 grade-change rate cannot be attributed to lesion degradation rather than grader "
                   "instability. A t=0 reconstruction baseline is added."),
        "unchanged": ["design.json", "jobs.jsonl", "plan_hashes.json", "primary endpoint (t=318 DDPM grade-change rate)",
                      "scripts/run_grader_proxy.py", "scripts/analyze_grader_proxy.py"],
        "new_condition": {
            "description": "t=0 reconstructions, all 81 images, DDPM and DDIM eta=0, forward draw 0, lambda=1",
            "follows_frozen_jobs": "the 162 frozen E1 jobs with t=0, forward_index 0, reverse_seed 20000000, num_steps 1 "
                                   "(one deterministic step; forward_seed = frozen value), copied verbatim to amendment_01_jobs.jsonl",
            "n_jobs": len(jobs),
            "reconstruction_source": ("design.json reconstruction_source_rule: the frozen E1 record of the same job_id holds "
                                      f"full_rgb ({have}/{len(jobs)} present), converted with the same to_u8 rule; "
                                      "selftest recomputes one job per sampler (memory fraction 0.2), expected max abs diff 0.0"),
            "grader_input": "identical to the main plan (uint8 PNG -> grader native preprocessing)",
        },
        "secondary_quantities_post_hoc": {
            "a": "grade-change rate at t=0 (argmax recon != argmax input), DDPM and DDIM",
            "b": "paired difference in grade-change rate, t=318 minus t=0, per sampler; per-image indicator differences, "
                 "image bootstrap 20,000 resamples, numpy default_rng(20261111), percentile 95% interval",
            "c": "mean |dE[grade]| at t=0, and the paired difference t=318 minus t=0 (same bootstrap)",
            "d": "a-c repeated for the 40 SE images",
        },
        "t318_source": "the main plan's t=318 reconstructions as graded in grades.csv (same input reference rows)",
        "reporting": "separate 'Amendment 01 (post hoc)' section in analysis/grader_proxy.json (key amendment_01_post_hoc) "
                     "and SUMMARY.md, plus analysis/amendment_01.json; the primary endpoint stays unchanged and labelled primary",
    }
    M.atomic_json(AMD, amd)
    M.atomic_json(HASHES, {"amendment_01.json": M.sha(AMD), "amendment_01_jobs.jsonl": M.sha(JOBS),
                           "grader_weights": M.sha(M.GRADER_CKPT),
                           "plan_hashes.json_unchanged": M.sha(OUT / "plan_hashes.json"),
                           "code": {p: M.sha(ROOT / p) for p in CODE}})
    print(f"amendment plan written: {len(jobs)} jobs, frozen full_rgb present {have}")


def verify():
    h = M.read(HASHES)
    assert M.sha(AMD) == h["amendment_01.json"] and M.sha(JOBS) == h["amendment_01_jobs.jsonl"]
    assert M.sha(M.GRADER_CKPT) == h["grader_weights"]
    assert M.sha(OUT / "plan_hashes.json") == h["plan_hashes.json_unchanged"]
    for p, v in h["code"].items(): assert M.sha(ROOT / p) == v, f"code changed: {p}"
    return [json.loads(l) for l in JOBS.read_text().splitlines()]


def selftest():
    jobs = verify()
    M.MEM_FRACTION = MEM  # Recon() applies torch.cuda.set_per_process_memory_fraction(M.MEM_FRACTION)
    rec = M.Recon(); res = {"utc": datetime.now(timezone.utc).isoformat(), "memory_fraction": MEM, "jobs": []}
    for s in ("ddpm", "ddim"):
        j = next(q for q in jobs if q["sampler"] == s)
        t0 = time.monotonic(); pred = rec(j); el = time.monotonic() - t0
        full = frozen_full(j)
        res["jobs"].append({"job": j, "elapsed_seconds": el, "full_rgb_max_abs_diff": float(np.abs(full.astype(np.float64) - pred).max()),
                            "max_abs_diff_vs_input": float(np.abs(pred - rec.input_for(j)).max())})
    res["passed"] = all(r["full_rgb_max_abs_diff"] < M.TOL for r in res["jobs"])
    M.atomic_json(OUT / "amendment_01_selftest.json", res)
    print(json.dumps([{k: r[k] for k in ("elapsed_seconds", "full_rgb_max_abs_diff", "max_abs_diff_vs_input")} | {"sampler": r["job"]["sampler"]} for r in res["jobs"]], indent=1))
    assert res["passed"]


def grade():
    jobs = verify()
    assert M.read(OUT / "amendment_01_selftest.json")["passed"]
    torch.cuda.set_per_process_memory_fraction(MEM)
    g = M.Grader(); rows = []; fz = OUT / "frozen_png"; fz.mkdir(exist_ok=True)
    for j in jobs:
        pth = fz / f"{j['job_id']}.png"
        if not pth.exists():
            full = frozen_full(j); assert full is not None and full.dtype == np.float32
            M.save_png(pth, M.to_u8(full))
        p = g.probs(Image.open(pth))
        rows.append({"image_id": j["image_id"], "condition": "recon", "sampler": "ddpm" if j["sampler"] == "ddpm" else "ddim_eta0",
                     "t": 0, "lambda": 1, "lesion_id": "", "job_id": j["job_id"], "source": str(pth.relative_to(ROOT)),
                     **{f"p{k}": p[k] for k in range(5)}, "pred": int(p.argmax()), "expected": float(p @ np.arange(5)),
                     "p_referable": float(p[2:].sum()), "recon_source": "frozen_full_rgb"})
    tmp = GRADES.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.replace(tmp, GRADES)
    print(f"graded {len(rows)} t=0 reconstructions")


def after_main():
    pid = M.read(OUT / "status.json").get("pid")
    log = OUT / "amendment_01_after_main.log"
    def note(s):
        with log.open("a", encoding="utf-8") as f: f.write(f"{datetime.now(timezone.utc).isoformat()} {s}\n")
    note(f"waiting for main runner pid {pid}")
    while pid and subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout.find(str(pid)) >= 0:
        time.sleep(60)
    note(f"main runner exited; main status = {M.read(OUT / 'status.json').get('state')}")
    if not GRADES.exists(): grade()
    r = subprocess.run([sys.executable, str(ROOT / "scripts/analyze_grader_proxy_t0.py")], capture_output=True, text=True)
    note(f"amendment analysis exit {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


if __name__ == "__main__":
    mode = sys.argv[1]
    {"plan": plan, "selftest": selftest, "grade": grade, "after-main": after_main}[mode]()
