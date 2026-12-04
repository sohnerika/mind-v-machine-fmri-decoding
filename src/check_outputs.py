import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
ENC = REPO / "results" / "encoding" / "resnet50"
DEC = REPO / "results" / "decoding" / "resnet50"
problems = []

# split (04)
s = np.load(REPO / "results" / "split" / "CSI1_split.npz")
if len(s["train_idx"]) != 3933 or len(s["test_idx"]) != 983:
    problems.append("split sizes changed")
if np.bincount(s["cv_fold"]).tolist() != [787, 787, 787, 786, 786]:
    problems.append("CV fold sizes changed")

# Y (03)
voxels = {"EarlyVis": 495, "LOC": 342, "OPA": 288, "PPA": 331, "RSC": 229}
for roi, nv in voxels.items():
    y = np.load(REPO / "results" / "y" / f"CSI1_{roi}.npy")
    if y.shape != (4916, nv) or np.isnan(y).any():
        problems.append(f"Y for {roi} changed or has NaN")

# features (05), not tracked in git, so skip if they're not downloaded
info_file = REPO / "results" / "features" / "resnet50" / "CSI1_info.json"
if info_file.exists():
    info = json.loads(info_file.read_text())
    print("feature info:", info.get("layer_shapes", info.get("layers")))
else:
    print("feature info: results/features/ not found, skipping")

# Table 1 (06)
table1 = {
    "EarlyVis": [0.579, 0.624, 0.690, 0.595],
    "LOC":      [0.506, 0.568, 0.710, 0.678],
    "OPA":      [0.488, 0.542, 0.670, 0.669],
    "PPA":      [0.560, 0.616, 0.726, 0.704],
    "RSC":      [0.584, 0.623, 0.731, 0.790],
}
summ = pd.read_csv(ENC / "CSI1_summary.csv")
t = summ.pivot(index="ROI", columns="layer", values="median_r_over_nc")
for roi, vals in table1.items():
    got = t.loc[roi, ["layer1", "layer2", "layer3", "layer4"]].round(3).tolist()
    if got != vals:
        problems.append(f"Table 1 {roi}: expected {vals}, got {got}")
n_ok = summ[summ.layer == "layer1"]["voxels_nc_ok"].sum()
if n_ok != 1423:
    problems.append(f"voxels with NC > 0.1: expected 1423, got {n_ok}")

# Method 2 decoding (09 to 14)
def top1(csv):
    return round((pd.read_csv(DEC / csv)["rank"] == 1).mean(), 3)

if top1("CSI1_decoding.csv") != 0.046:
    problems.append(f"independent-voxel top-1: expected 0.046, got {top1('CSI1_decoding.csv')}")
if top1("CSI1_decoding_covariance.csv") != 0.160:
    problems.append(f"full-covariance top-1: expected 0.160, got {top1('CSI1_decoding_covariance.csv')}")
noise = np.load(DEC / "CSI1_noise_model.npz")
if noise["keep"].sum() != 1423 or round(float(noise["alpha"]), 2) != 0.70:
    problems.append("decoder voxels or shrinkage alpha changed")
priors = pd.read_csv(DEC / "CSI1_priors.csv")
if priors["top1"].round(3).tolist() != [0.046, 0.046]:
    problems.append("flat vs source prior results changed")
gauss = pd.read_csv(DEC / "CSI1_gaussian_prior.csv")
if gauss.loc[gauss["prior"] == "chosen by training CV", "w"].item() != 0:
    problems.append("Gaussian prior weight chosen by CV is no longer 0")
layers = pd.read_csv(DEC / "CSI1_single_layer_decoding.csv").set_index("model")["top1"].round(3)
if layers.tolist() != [0.045, 0.077, 0.173, 0.068, 0.160]:
    problems.append(f"single-layer top-1 changed: {layers.tolist()}")

if problems:
    print("PROBLEMS FOUND:")
    for p in problems:
        print(" -", p)
else:
    print("All checks passed: split, Y, Table 1, and Method 2 decoding match the report.")
