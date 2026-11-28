"""Amendment 01 (POST HOC) analysis: t = 0 reconstruction noise floor for the grading proxy.

Run AFTER scripts/analyze_grader_proxy.py (which rewrites the main JSON/summary); this script adds a
separate 'amendment_01_post_hoc' key and an 'Amendment 01 (post hoc)' section, and writes analysis/amendment_01.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python scripts/analyze_grader_proxy_t0.py
"""
import csv, json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "grader_proxy"
B, SEED = 20000, 20261111
MARK = "<!-- AMENDMENT_01_POST_HOC -->"


def boot(v):
    v = np.asarray(v, float); rng = np.random.default_rng(SEED)
    s = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
    return {"estimate": float(v.mean()), "ci95": [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))], "n": len(v)}


def load(p):
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    for r in rows: r["pred"] = int(r["pred"]); r["expected"] = float(r["expected"])
    return rows


def main():
    design = json.loads((OUT / "design.json").read_text(encoding="utf-8"))
    main_rows, t0_rows = load(OUT / "grades.csv"), load(OUT / "grades_amendment_01.csv")
    inp = {r["image_id"]: r for r in main_rows if r["condition"] == "input"}
    rec = {}
    for r in main_rows + t0_rows:
        if r["condition"] == "recon" and r["lesion_id"] == "":
            rec.setdefault((r["sampler"], int(r["t"])), {})[r["image_id"]] = r
    se = set(design["cohort"]["se_images"])
    subsets = {"all": design["cohort"]["images"], "se": [i for i in design["cohort"]["images"] if i in se]}
    res = {"label": "Amendment 01 (POST HOC; added after interim results; not part of the pre-specified plan)",
           "amendment_file": "amendment_01.json", "primary_endpoint_unchanged": "see 'primary' (t=318 DDPM) in the main analysis",
           "results": {}}
    for s in ("ddpm", "ddim_eta0"):
        a, b = rec.get((s, 0), {}), rec.get((s, 318), {})
        for name, ids in subsets.items():
            ids = [i for i in ids if i in a and i in b and i in inp]
            if not ids: continue
            ch0 = np.array([a[i]["pred"] != inp[i]["pred"] for i in ids], float)
            ch3 = np.array([b[i]["pred"] != inp[i]["pred"] for i in ids], float)
            d0 = np.array([abs(a[i]["expected"] - inp[i]["expected"]) for i in ids])
            d3 = np.array([abs(b[i]["expected"] - inp[i]["expected"]) for i in ids])
            res["results"][f"{s}/{name}"] = {
                "n": len(ids),
                "a_grade_change_rate_t0": boot(ch0), "grade_change_rate_t318": boot(ch3),
                "b_paired_diff_grade_change_t318_minus_t0": boot(ch3 - ch0),
                "c_mean_abs_dE_t0": boot(d0), "mean_abs_dE_t318": boot(d3),
                "c_paired_diff_abs_dE_t318_minus_t0": boot(d3 - d0),
                "discordant_pairs": {"changed_t318_only": int(((ch3 == 1) & (ch0 == 0)).sum()),
                                     "changed_t0_only": int(((ch3 == 0) & (ch0 == 1)).sum())},
                "t318_source_counts": {k: sum(b[i].get("recon_source") == k for i in ids) for k in ("recomputed", "frozen_full_rgb")}}
    (OUT / "analysis").mkdir(exist_ok=True)
    (OUT / "analysis" / "amendment_01.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    mp = OUT / "analysis" / "grader_proxy.json"
    if mp.exists():
        m = json.loads(mp.read_text(encoding="utf-8")); m["amendment_01_post_hoc"] = res
        mp.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pct = lambda b: f"{b['estimate']*100:.1f}% [{b['ci95'][0]*100:.1f}, {b['ci95'][1]*100:.1f}]"
    pp = lambda b: f"{b['estimate']*100:+.1f}%p [{b['ci95'][0]*100:+.1f}, {b['ci95'][1]*100:+.1f}]"
    num = lambda b: f"{b['estimate']:.3f} [{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}]"
    L = [MARK, "", "## Amendment 01 (post hoc): t = 0 reconstruction reference",
         "> **Post hoc analysis.** Added after interim results to gauge the instability of the grader itself. "
         "The planned primary measure (grade-change proportion at t = 318, DDPM) is unchanged. Record: amendment_01.json.", "",
         "| Sampler / set | n | Grade change t=0 | Grade change t=318 | Difference (318-0) | abs dE t=0 | abs dE t=318 | Difference (318-0) |",
         "|---|---|---|---|---|---|---|---|"]
    for k, r in res["results"].items():
        L.append(f"| {k} | {r['n']} | {pct(r['a_grade_change_rate_t0'])} | {pct(r['grade_change_rate_t318'])} | "
                 f"{pp(r['b_paired_diff_grade_change_t318_minus_t0'])} | {num(r['c_mean_abs_dE_t0'])} | {num(r['mean_abs_dE_t318'])} | "
                 f"{num(r['c_paired_diff_abs_dE_t318_minus_t0'])} |")
    L += ["", "- Differences are means of image-level paired differences with 95% image-bootstrap intervals (20,000 resamples).",
          "- The t = 0 reconstructions are the full_rgb of the frozen E1 records (same job, one reverse step), following the source rule in design.json.", ""]
    sp = OUT / "analysis" / "SUMMARY.md"
    if sp.exists():
        txt = sp.read_text(encoding="utf-8").split(MARK)[0].rstrip() + "\n\n"
        sp.write_text(txt + "\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps({k: {"t0": v["a_grade_change_rate_t0"]["estimate"], "diff": v["b_paired_diff_grade_change_t318_minus_t0"]}
                      for k, v in res["results"].items()}, indent=1))


if __name__ == "__main__":
    main()
