"""Table A1 and Fig. 5b (post hoc, descriptive): per-time lesion-minus-control normalized degradation.

A64, DDPM, 40 IDRiD images, read from the saved recoverability curves (no new reconstructions).
Image-bootstrap percentile intervals, 20,000 resamples, seed 20261023.
Writes TABLE_DIR/per_time_lesion_control.json.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from src.utils.paths import TABLE_DIR  # noqa: E402
src = ROOT / "outputs/main_evaluation/analysis/E1/image_curves.json"
curves = json.loads(src.read_text(encoding="utf-8"))
keys = sorted(k for k in curves if k.startswith("A64:"))
T = [0, 2, 5, 11, 23, 43, 77, 132, 214, 318, 427, 529, 619, 700]
beta = np.linspace(1e-4, 0.02, 1000)
abar = np.cumprod(1 - beta)
D = np.array([curves[k]["delta"] for k in keys])
assert D.shape == (40, len(T))
rng = np.random.default_rng(20261023)
idx = rng.integers(0, len(keys), size=(20000, len(keys)))
out = {"source": str(src.relative_to(ROOT)), "n_images": len(keys),
       "auc_mean_check": float(np.mean([curves[k]["auc"] for k in keys])), "rows": []}
for i, t in enumerate(T):
    boot = D[idx, i].mean(axis=1)
    out["rows"].append({"t": t, "noise_sd": float(np.sqrt(1 - abar[t]) / np.sqrt(abar[t])),
                        "mean": float(D[:, i].mean()),
                        "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
                        "positive": int((D[:, i] > 0).sum())})
TABLE_DIR.mkdir(parents=True, exist_ok=True)
(TABLE_DIR / "per_time_lesion_control.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
for r in out["rows"]:
    print(r["t"], round(r["noise_sd"], 3), round(r["mean"], 4), [round(x, 4) for x in r["ci95"]], r["positive"])
print("AUC check", round(out["auc_mean_check"], 4))
