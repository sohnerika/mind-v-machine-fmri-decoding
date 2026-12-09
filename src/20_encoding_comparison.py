
"""
Written by: Erika Sohn

What this code does:
* Compares ridge and ridge + MLP on the 983 test images, using metrics both
  models share: r / noise ceiling, raw r, R^2, RMSE, and MAE
* Each metric is computed per voxel, then summarized as a median over the
  voxels with noise ceiling > 0.1 (overall and per ROI)
* Paired bootstrap over test images (1,000 resamples, seed 0) gives a 95% CI
  for the difference ridge + MLP minus ridge on each metric

Inputs: results/encoding/mlp/CSI1_layer3_ridge_mlp.npz
        results/encoding/resnet50/ (CSI1_layer3_model.npz, CSI1_voxels.csv)
        results/y/ (CSI1_{ROI}.npy)
Outputs: results/encoding/mlp/CSI1_layer3_comparison.csv
Run from the repo root: python src/20_encoding_comparison.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

LAYER = "layer3"
NC_MIN = 0.1
N_BOOT = 1000
SEED = 0
ROIS = ["EarlyVis", "LOC", "OPA", "PPA", "RSC"]

REPO = Path(__file__).resolve().parent.parent
ENC = REPO / "results" / "encoding" / "resnet50"
MLP = REPO / "results" / "encoding" / "mlp"

# == LOAD == #
mlp = np.load(MLP / f"CSI1_{LAYER}_ridge_mlp.npz")
ridge06 = np.load(ENC / f"CSI1_{LAYER}_model.npz")
test_idx = mlp["test_idx"]
assert np.array_equal(test_idx, ridge06["test_idx"])
Y = np.hstack([np.load(REPO / "results" / "y" / f"CSI1_{r}.npy") for r in ROIS]).astype(np.float64)
Y_test = Y[test_idx]
roi_of_voxel = mlp["roi_of_voxel"]
voxels = pd.read_csv(ENC / "CSI1_voxels.csv")
nc = voxels[voxels.layer == LAYER].sort_values("voxel")["nc"].to_numpy()
ok = nc > NC_MIN

models = {
    "ridge (06)": ridge06["Y_pred"].astype(np.float64),
    "ridge (folds)": mlp["Y_pred_ridge"].astype(np.float64),
    "ridge + MLP": mlp["Y_pred"].astype(np.float64),
}


def metrics(P, Yt):
    """Per-voxel r, R^2, RMSE, and MAE between predictions P and responses Yt."""
    Pc, Yc = P - P.mean(0), Yt - Yt.mean(0)
    r = (Pc * Yc).sum(0) / np.sqrt((Pc * Pc).sum(0) * (Yc * Yc).sum(0))
    err = Yt - P
    r2 = 1 - (err ** 2).sum(0) / (Yc ** 2).sum(0)
    rmse = np.sqrt((err ** 2).mean(0))
    mae = np.abs(err).mean(0)
    return {"r / NC": r / nc, "raw r": r, "R^2": r2, "RMSE": rmse, "MAE": mae}


def summarize(m, sel):
    return {k: float(np.median(v[sel])) for k, v in m.items()}


# == POINT ESTIMATES == #
groups = {"all ROIs": ok} | {roi: ok & (roi_of_voxel == roi) for roi in ROIS}
rows = []
for name, P in models.items():
    m = metrics(P, Y_test)
    for g, sel in groups.items():
        rows.append({"model": name, "group": g, **summarize(m, sel)})
table = pd.DataFrame(rows)

# == PAIRED BOOTSTRAP: ridge + MLP minus ridge (same folds) == #
rng = np.random.default_rng(SEED)
A, B = models["ridge (folds)"], models["ridge + MLP"]
names = list(metrics(A[:5], Y_test[:5]).keys())
boot = {g: {k: [] for k in names} for g in groups}
for _ in range(N_BOOT):
    i = rng.integers(0, len(Y_test), len(Y_test)) # resample test images, same rows for both models
    ma, mb = metrics(A[i], Y_test[i]), metrics(B[i], Y_test[i])
    for g, sel in groups.items():
        for k in names:
            boot[g][k].append(np.median(mb[k][sel]) - np.median(ma[k][sel]))

diff_rows = []
for g, sel in groups.items():
    pa = table[(table.model == "ridge (folds)") & (table.group == g)].iloc[0]
    pb = table[(table.model == "ridge + MLP") & (table.group == g)].iloc[0]
    row = {"model": "difference (MLP - ridge)", "group": g}
    for k in names:
        lo, hi = np.percentile(boot[g][k], [2.5, 97.5])
        row[k] = pb[k] - pa[k]
        row[k + " CI low"], row[k + " CI high"] = lo, hi
    diff_rows.append(row)
table = pd.concat([table, pd.DataFrame(diff_rows)], ignore_index=True)
table.to_csv(MLP / f"CSI1_{LAYER}_comparison.csv", index=False)

# == PRINT == #
pd.set_option("display.width", 160)
print(f"Encoding comparison on 983 test images ({LAYER}, {ok.sum()} voxels with NC > {NC_MIN}), medians over voxels\n")
print(table[table.group == "all ROIs"][["model"] + names].round(4).to_string(index=False))
print("\n95% bootstrap CIs for the difference (ridge + MLP minus ridge), all ROIs:")
d = table[(table.model == "difference (MLP - ridge)") & (table.group == "all ROIs")].iloc[0]
for k in names:
    print(f"  {k:7s} {d[k]:+.4f}  [{d[k + ' CI low']:+.4f}, {d[k + ' CI high']:+.4f}]")
print("\nMedian r / noise ceiling by ROI:")
print(table[table.model != "difference (MLP - ridge)"].pivot(index="group", columns="model", values="r / NC")
      .loc[ROIS].round(3).to_string())
print(f"\nSaved to {MLP / f'CSI1_{LAYER}_comparison.csv'}")
