"""
Written by: Erika Sohn and Brianna Quinn

What this code does:
* Checks that the saved results still match the numbers in our report, so a
  rerun or code change that shifts a result gets caught
* Covers the split (04), brain responses (03), Table 1 and Table 2 (06, 07),
  the noise ceiling cutoff check (16), Method 2 decoding (09 to 14), copulas
  (18), and ridge vs. ridge + MLP (20, 21)
* Skips the feature check if results/features/ isn't downloaded

Inputs: results/ (split, y, encoding, decoding, copulas)
Outputs: printed list of problems, or a message that all checks passed
Run from the repo root: python src/check_outputs.py
"""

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

# Table 2 image bootstrap (07): which layer differences are reliable
t2 = pd.read_csv(ENC / "CSI1_table2_bootstrap.csv")
t2 = t2[t2["method"] == "image"].set_index(["comparison", "ROI"])
includes_zero = (t2["ci_low"] < 0) & (t2["ci_high"] > 0)
ties = sorted(includes_zero[includes_zero].index.tolist())
expected_ties = [("layer3-layer4", "OPA"), ("layer3-layer4", "PPA"), ("layer4-layer1", "EarlyVis")]
if ties != expected_ties:
    problems.append(f"Table 2 CIs that include 0 changed: {ties}")

# noise ceiling cutoff robustness (16): best layer per ROI at each cutoff
rob = pd.read_csv(ENC / "CSI1_nc_cutoff_robustness.csv")
best = rob[rob["is_best_layer"]].set_index(["cutoff", "ROI"])["layer"]
for cut in [0.1, 0.2, 0.3]:
    got = best.loc[cut].to_dict()
    if got != {"EarlyVis": "layer3", "LOC": "layer3", "OPA": "layer3", "PPA": "layer3", "RSC": "layer4"}:
        problems.append(f"best layer per ROI at NC > {cut} changed: {got}")
if best.loc[(0.05, "OPA")] != "layer4":
    problems.append("OPA best layer at NC > 0.05 is no longer layer4")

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

# copulas (18): RQ3 hypotheses H1 independence, H2 Gaussian, H3 Student-t
COP = REPO / "results" / "copulas" / "resnet50"
cop = pd.read_csv(COP / "CSI1_copula_voxels.csv")
if len(cop) != 4 * 1423:
    problems.append(f"copula rows: expected {4 * 1423}, got {len(cop)}")
h = pd.crosstab(cop["ROI"], cop["best_hypothesis"], normalize="index")
if (h["gaussian"] < 0.8).any():
    problems.append(f"Gaussian copula no longer wins over 80% of fits in every ROI: {h['gaussian'].round(3).to_dict()}")
if round((cop["gauss_minus_t"] > 2).mean(), 3) != 0.022:
    problems.append("share of fits where Student-t beats Gaussian by more than 2 AIC changed")

# ridge vs ridge + MLP (20, 21): the MLP adds almost nothing before or after decoding
MLP_ENC = REPO / "results" / "encoding" / "mlp"
MLP_DEC = REPO / "results" / "decoding" / "mlp"
comp = pd.read_csv(MLP_ENC / "CSI1_layer3_comparison.csv").set_index(["model", "group"])
d = comp.loc[("difference (MLP - ridge)", "all ROIs")]
if round(d["r / NC"], 3) != 0.002 or not (d["r / NC CI low"] > 0):
    problems.append(f"ridge + MLP r / NC gain changed: {d['r / NC']:.4f} [{d['r / NC CI low']:.4f}, {d['r / NC CI high']:.4f}]")
mdec = pd.read_csv(MLP_DEC / "CSI1_layer3_mlp_decoding.csv").set_index("model")
if mdec["top1"].round(3).tolist() != [0.174, 0.176, 0.002]:
    problems.append(f"ridge vs ridge + MLP decoding top-1 changed: {mdec['top1'].round(3).tolist()}")
dd = mdec.loc["difference (MLP - ridge)"]
if not (dd["top1_low"] < 0 < dd["top1_high"]):
    problems.append("ridge + MLP top-1 gain CI no longer includes 0")

if problems:
    print("PROBLEMS FOUND:")
    for p in problems:
        print(" -", p)
else:
    print("All checks passed: split, Y, Tables 1 and 2, NC cutoff check, Method 2 decoding, copulas, and ridge vs. ridge + MLP match the report.")
