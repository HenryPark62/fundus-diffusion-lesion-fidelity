"""Analysis of the exploratory automated-grader proxy (see scripts/run_grader_proxy.py).

EXPLORATORY AUTOMATED-GRADER PROXY. Not a reader study and not clinical validation.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python scripts/analyze_grader_proxy.py

Reads outputs/grader_proxy/{design.json, grades.csv, recon/*.json}; writes
outputs/grader_proxy/analysis/grader_proxy.json and SUMMARY.md.
Works on partial runs (reports completeness per condition).
"""
import csv, json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "grader_proxy"
B = 20000
SEED = 20261111


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def boot(values, stat=np.mean):
    v = np.asarray(values, dtype=float); n = len(v)
    if n == 0: return None
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(B, n))
    s = np.array([stat(v[i]) for i in idx]) if stat is not np.mean else v[idx].mean(1)
    return {"estimate": float(stat(v)), "ci95": [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))], "n": n}


def boot_ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float); n = len(num)
    rng = np.random.default_rng(SEED); idx = rng.integers(0, n, size=(B, n))
    d = den[idx].mean(1); r = num[idx].mean(1) / np.where(d == 0, np.nan, d)
    return {"estimate": float(num.mean() / den.mean()) if den.mean() != 0 else None,
            "ci95": [float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5))], "n": n}


def compare(ref, new, ids):
    ids = [i for i in ids if i in ref and i in new]
    if not ids: return None
    pr = np.array([ref[i]["pred"] for i in ids]); pn = np.array([new[i]["pred"] for i in ids])
    er = np.array([ref[i]["expected"] for i in ids]); en = np.array([new[i]["expected"] for i in ids])
    rr = np.array([ref[i]["p_referable"] for i in ids]); rn = np.array([new[i]["p_referable"] for i in ids])
    trans = np.zeros((5, 5), int)
    for a, b in zip(pr, pn): trans[a, b] += 1
    return {"n": len(ids),
            "grade_changed": boot((pr != pn).astype(float)),
            "grade_changed_by_2plus": boot((np.abs(pr - pn) >= 2).astype(float)),
            "grade_down": float(np.mean(pn < pr)), "grade_up": float(np.mean(pn > pr)),
            "abs_expected_change": boot(np.abs(en - er)),
            "signed_expected_change": boot(en - er),
            "abs_p_referable_change": boot(np.abs(rn - rr)),
            "signed_p_referable_change": boot(rn - rr),
            "referable_call_flip": boot(((pr >= 2) != (pn >= 2)).astype(float)),
            "referable_rate_ref": float(np.mean(pr >= 2)), "referable_rate_new": float(np.mean(pn >= 2)),
            "transition_matrix_ref_rows_new_cols": trans.tolist(),
            "changed_images": [i for i, a, b in zip(ids, pr, pn) if a != b]}


def main():
    design = read(OUT / "design.json")
    rows = list(csv.DictReader((OUT / "grades.csv").open(encoding="utf-8")))
    for r in rows:
        r["pred"] = int(r["pred"]); r["expected"] = float(r["expected"]); r["p_referable"] = float(r["p_referable"])
    allids = design["cohort"]["images"]; se = set(design["cohort"]["se_images"])
    flagged = set(design["grader"]["overlap_check"]["flagged_idrid_images"])
    subsets = {"all": allids, "se": [i for i in allids if i in se], "non_se": [i for i in allids if i not in se],
               "all_excl_phash_flagged": [i for i in allids if i not in flagged],
               "se_excl_phash_flagged": [i for i in allids if i in se and i not in flagged]}
    inp = {r["image_id"]: r for r in rows if r["condition"] == "input"}
    raw = {r["image_id"]: r for r in rows if r["condition"] == "raw_jpeg"}
    recon = {}
    for r in rows:
        if r["condition"] == "recon" and r["lesion_id"] == "":
            recon.setdefault((r["sampler"], int(r["t"])), {})[r["image_id"]] = r
    jobs = [json.loads(l) for l in (OUT / "jobs.jsonl").read_text().splitlines()]
    ver = []
    for j in jobs:
        p = OUT / "recon" / f"{j['job_id']}.json"
        if p.exists(): ver.append(read(p)["frozen_comparison"])
    res = {"framing": design["framing"], "grader": {k: design["grader"][k] for k in ("path", "sha256", "source", "architecture", "reported_performance")},
           "overlap_check": {k: v for k, v in design["grader"]["overlap_check"].items() if k != "flagged_detail"},
           "completeness": {"jobs_total": len(jobs), "jobs_done": len(ver),
                            "graded_recon_source_counts": {s: sum(r["condition"] == "recon" and r.get("recon_source") == s for r in rows)
                                                           for s in ("recomputed", "frozen_full_rgb")},
                            "conditions": {f"{s}_t{t}": len(v) for (s, t), v in sorted(recon.items())}},
           "frozen_verification": {"n": len(ver), "all_match_1e-4": all(v["match"] for v in ver) if ver else None,
                                   "max_abs_diff": max((v["max_abs_diff"] for v in ver if v["max_abs_diff"] is not None), default=None),
                                   "n_with_full_rgb": sum("full_rgb_max_abs_diff" in v for v in ver)},
           "input_grade_distribution": {k: [int(sum(inp[i]["pred"] == g for i in ids if i in inp)) for g in range(5)] for k, ids in subsets.items()},
           "raw_jpeg_vs_input": {k: compare(raw, inp, ids) for k, ids in subsets.items() if k in ("all", "se")},
           "recon_vs_input": {}}
    for (s, t), d in sorted(recon.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        res["recon_vs_input"][f"{s}_t{t}"] = {k: compare(inp, d, ids) for k, ids in subsets.items()}
    prim = res["recon_vs_input"].get("ddpm_t318", {}).get("all")
    res["primary"] = None if prim is None else {"definition": design["endpoints"]["primary"], "n": prim["n"],
                                                "proportion_grade_changed": prim["grade_changed"]}
    # lambda secondary
    cf = {}
    for r in rows:
        if r["condition"] == "cf_input": cf[(r["image_id"], float(r["lambda"]))] = r
        if r["condition"] == "recon" and r["lesion_id"] != "": cf[(r["image_id"], float(r["lambda"]), "rec")] = r
    man = read(ROOT / "outputs/main_cohort/cohort_manifest.json")
    les = {l["lesion_id"]: l for l in man["lesions"]}
    lid = {r["image_id"]: r["lesion_id"] for r in rows if r["condition"] == "cf_input"}
    d318 = recon.get(("ddpm", 318), {})
    lam_ids = [i for i in sorted(se) if (i, 0.5) in cf and (i, 1.5) in cf and (i, 0.5, "rec") in cf and (i, 1.5, "rec") in cf and i in d318]
    if lam_ids:
        din = np.array([cf[(i, 1.5)]["expected"] - cf[(i, 0.5)]["expected"] for i in lam_ids])
        drec = np.array([cf[(i, 1.5, "rec")]["expected"] - cf[(i, 0.5, "rec")]["expected"] for i in lam_ids])
        rin = np.array([cf[(i, 1.5)]["p_referable"] - cf[(i, 0.5)]["p_referable"] for i in lam_ids])
        rrec = np.array([cf[(i, 1.5, "rec")]["p_referable"] - cf[(i, 0.5, "rec")]["p_referable"] for i in lam_ids])
        sin, srec = [], []
        for i in lam_ids:
            c = les[lid[i]]["achieved_contrasts"]
            ein = [cf[(i, 0.5)]["expected"], inp[i]["expected"], cf[(i, 1.5)]["expected"]]
            erec = [cf[(i, 0.5, "rec")]["expected"], d318[i]["expected"], cf[(i, 1.5, "rec")]["expected"]]
            sin.append(np.polyfit(c, ein, 1)[0]); srec.append(np.polyfit(c, erec, 1)[0])
        b_in = boot(din)
        lam = {"n": len(lam_ids), "delta_expected_input_l15_minus_l05": b_in, "delta_expected_recon_l15_minus_l05": boot(drec),
               "delta_p_referable_input": boot(rin), "delta_p_referable_recon": boot(rrec),
               "slope_expected_vs_contrast_input": boot(sin), "slope_expected_vs_contrast_recon": boot(srec),
               "argmax_changes_across_lambda_input": int(sum(len({cf[(i, l)]["pred"] for l in (0.5, 1.5)} | {inp[i]["pred"]}) > 1 for i in lam_ids)),
               "argmax_changes_across_lambda_recon": int(sum(len({cf[(i, l, "rec")]["pred"] for l in (0.5, 1.5)} | {d318[i]["pred"]}) > 1 for i in lam_ids))}
        excl0 = b_in["ci95"][0] > 0 or b_in["ci95"][1] < 0
        lam["ratio_rule"] = "ratio reported only if CI of mean Delta_input excludes 0"
        lam["ratio_recon_over_input"] = boot_ratio(drec, din) if excl0 else None
        res["lambda_secondary"] = lam
    (OUT / "analysis").mkdir(exist_ok=True)
    (OUT / "analysis" / "grader_proxy.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_md(res, design)
    print(json.dumps({"primary": res["primary"], "completeness": res["completeness"]}, indent=1))


def f(b, pct=False, nd=3):
    if b is None: return "NA"
    m = 100 if pct else 1; u = "%" if pct else ""
    e, (lo, hi) = b["estimate"] * m, b["ci95"]
    return f"{e:.{1 if pct else nd}f}{u} [{lo*m:.{1 if pct else nd}f}, {hi*m:.{1 if pct else nd}f}]"


def write_md(res, design):
    L = ["# Exploratory automated-grader proxy: summary", "",
         "> **Exploratory automated-grader proxy. Not a reader study and not clinical validation; no reference (ground-truth) grade is used.** "
         "It measures only how often, and by how much, the same grader assigns a different grade to an input and to its A64 reconstruction.", "",
         "## Grader", f"- {res['grader']['source']}",
         f"- Architecture: {res['grader']['architecture']}",
         f"- Weights sha256: `{res['grader']['sha256']}`",
         f"- Reported performance: APTOS valid QWK {res['grader']['reported_performance']['aptos_valid']['qwk_high']:.3f}, "
         f"IDRiD (455 images, external) QWK {res['grader']['reported_performance']['idrid']['qwk_high']:.3f}, accuracy {res['grader']['reported_performance']['idrid']['accuracy_high']:.3f}",
         f"- Training data: {res['overlap_check']['grader_training_source']}. IDRiD was not used for training.",
         f"- Overlap check (pHash <= 4): {res['overlap_check']['grader_training_images_flagged']} grader training/validation APTOS images "
         f"matched {len(res['overlap_check']['flagged_idrid_images'])} IDRiD images ({', '.join(res['overlap_check']['flagged_idrid_images'])}). "
         "Most matches are unrelated APTOS images clustering on two IDRiD images, which suggests pHash collisions rather than true duplicates; a sensitivity analysis without those images is reported as well.", "",
         "## Progress", f"- Recomputed reconstructions: {res['completeness']['jobs_done']}/{res['completeness']['jobs_total']} jobs",
         f"- Source of the graded reconstructions: recomputed {res['completeness']['graded_recon_source_counts']['recomputed']}, "
         f"full_rgb of the frozen record (same job, same code path) {res['completeness']['graded_recon_source_counts']['frozen_full_rgb']}",
         f"- Agreement with the frozen records: all {res['frozen_verification']['n']} within 1e-4 = {res['frozen_verification']['all_match_1e-4']}, "
         f"maximum absolute difference {res['frozen_verification']['max_abs_diff']}", ""]
    if res["primary"]:
        p = res["primary"]["proportion_grade_changed"]
        L += ["## Primary measure (t = 318, DDPM, 81 images)",
              f"- Images whose predicted grade differs from that of the input: **{f(p, True)}** (n = {p['n']}, 95% image-bootstrap interval, 20,000 resamples)", ""]
    L += ["## Results by time and sampler (all 81 images / 40 SE images)", "",
          "| Condition | n | Grade changed | Changed by >= 2 | Mean abs dE[grade] | Mean signed dE[grade] | Mean abs dP(>=2) | Referable call flipped |",
          "|---|---|---|---|---|---|---|---|"]
    for cond, d in res["recon_vs_input"].items():
        for sub in ("all", "se", "non_se"):
            c = d.get(sub)
            if not c: continue
            L.append(f"| {cond} / {sub} | {c['n']} | {f(c['grade_changed'], True)} | {f(c['grade_changed_by_2plus'], True)} | "
                     f"{f(c['abs_expected_change'])} | {f(c['signed_expected_change'])} | {f(c['abs_p_referable_change'])} | {f(c['referable_call_flip'], True)} |")
    L += ["", "## Sensitivity: images flagged by the pHash check excluded"]
    for cond, d in res["recon_vs_input"].items():
        c = d.get("all_excl_phash_flagged")
        if c: L.append(f"- {cond}: n = {c['n']}, grade changed {f(c['grade_changed'], True)}, abs dE {f(c['abs_expected_change'])}")
    rj = res["raw_jpeg_vs_input"].get("all")
    if rj:
        L += ["", "## Reference: effect of the preprocessing itself",
              f"- Original JPEG (grader's own pipeline) vs 512 FOV cache input: grade changed {f(rj['grade_changed'], True)}, abs dE {f(rj['abs_expected_change'])}. "
              "Used only as a baseline for the size of reconstruction-induced changes."]
    lam = res.get("lambda_secondary")
    if lam:
        L += ["", f"## Secondary: lesion contrast manipulation (lambda = 0.5 / 1 / 1.5, t = 318 DDPM, {lam['n']} SE images)",
              f"- Input E[grade](lambda 1.5) - E[grade](lambda 0.5): {f(lam['delta_expected_input_l15_minus_l05'], nd=4)}",
              f"- Same difference on reconstructions: {f(lam['delta_expected_recon_l15_minus_l05'], nd=4)}",
              f"- Slope dE[grade]/dcontrast, input: {f(lam['slope_expected_vs_contrast_input'], nd=4)}, reconstruction: {f(lam['slope_expected_vs_contrast_recon'], nd=4)}",
              f"- Images whose argmax grade changed across lambda: input {lam['argmax_changes_across_lambda_input']}, reconstruction {lam['argmax_changes_across_lambda_recon']}",
              ("- Ratio (reconstruction/input): " + f(lam["ratio_recon_over_input"], nd=3)) if lam["ratio_recon_over_input"] else
              "- The interval of the input difference includes 0, so the ratio is not reported (planned rule). For this grader, the effect of changing one lesion's contrast is not distinguishable even on the inputs."]
    L += ["", "## Limitations",
          "- Self-agreement of one grader (ConvNeXt-Tiny trained on APTOS), not a change in diagnostic accuracy. There are no reference grades and no readers.",
          "- The grader sees 224 x 224 images, so much of the information of small SE lesions is already lost; grade changes may come from global colour or texture changes rather than from lesion loss, and this design cannot separate the two.",
          "- One forward draw and one reverse seed per condition; grade variation due to sampler stochasticity was not measured.",
          "- The 81 IDRiD images are external data for the grader (accuracy about 0.57 on 455 IDRiD images), so the predictions on the inputs are themselves uncertain.",
          "- Plan files: design.json, jobs.jsonl, plan_hashes.json (written before reconstruction and grading)."]
    (OUT / "analysis" / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
