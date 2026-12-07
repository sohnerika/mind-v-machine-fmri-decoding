"""
Written by: Brianna Quinn

What this code does:
* Compares Method 2 decoding with each single ResNet-50 layer (layer1 to
  layer4) against the composite model from 08 (each voxel's own best layer)
* Runs the same decoder as 11_decode_covariance.py for every model: held-out
  training predictions from the CV folds, full noise covariance shrunk toward
  the diagonal, flat prior, same voxels (noise ceiling > 0.1)
* Picks the shrinkage alpha separately for each model on the training images
  only, so every layer gets its best noise model and the comparison is fair
* Reports top-1 and top-5 accuracy and median rank on the 983 test images,
  with 95% image-level bootstrap CIs (same as 07 and 13) on each model and
  on the paired difference from the composite

Inputs: results/decoding/resnet50/CSI1_composite_model.npz
        results/encoding/resnet50/ (CSI1_layer*_model.npz, Y_pred, Z_train, lam)
        results/y/ (CSI1_{ROI}.npy, CSI1_{ROI}_repeats.npy, CSI1_images.csv)
        results/split/CSI1_split.npz
Outputs: results/decoding/resnet50/CSI1_single_layer_decoding.csv (one row
         per model, with CIs)
Run from the repo root: python src/14_single_layer_decoding.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SUBJ = "CSI1"
MODEL = "resnet50"
LAYERS = ["layer1", "layer2", "layer3", "layer4"]
ROIS = ["EarlyVis", "LOC", "OPA", "PPA", "RSC"]
REPO = Path(__file__).resolve().parent.parent
YDIR = REPO / "results" / "y"
ENC = REPO / "results" / "encoding" / MODEL
SPLIT = REPO / "results" / "split" / f"{SUBJ}_split.npz"
DEC = REPO / "results" / "decoding" / MODEL
NC_MIN = 0.1 # same threshold as 06
TOP_K = 5
ALPHAS = np.arange(0.1, 1.0, 0.1) # shrinkage toward the diagonal to try
N_BOOT = 1000 # same as 07

# == STEP 1: LOAD DATA == #

comp = np.load(DEC / f"{SUBJ}_composite_model.npz")
test_idx = comp["test_idx"]
best_layer = comp["best_layer"]
resid_var = comp["resid_var"]

split = np.load(SPLIT)
train_idx = split["train_idx"]
cv_fold = split["cv_fold"]
n_folds = len(np.unique(cv_fold))

Ys = []
Rs = []
for roi in ROIS:
    Ys.append(np.load(YDIR / f"{SUBJ}_{roi}.npy").astype(np.float64))
    Rs.append(np.load(YDIR / f"{SUBJ}_{roi}_repeats.npy").astype(np.float64))
Y = np.hstack(Ys)
R = np.concatenate(Rs, axis=2)
Y_train = Y[train_idx]
Y_test = Y[test_idx]
images = pd.read_csv(YDIR / f"{SUBJ}_images.csv")
n = len(test_idx)

m = {}
for layer in LAYERS:
    m[layer] = np.load(ENC / f"{SUBJ}_{layer}_model.npz")
print(f"{SUBJ}: {len(train_idx)} train / {n} test images, {Y.shape[1]} voxels")

# == STEP 2: NOISE CEILING FILTER (same as 09) == #

n_pres_test = images["n_presentations"].to_numpy()[test_idx]
var_noise = np.nanmean(np.nanvar(R, axis=1, ddof=1), axis=0)
var_signal = np.clip(1.0 - var_noise, 0, None)
den = var_signal + var_noise * np.mean(1.0 / n_pres_test)
nc = np.zeros_like(den)
good = den > 0
nc[good] = np.sqrt(var_signal[good] / den[good])

# same voxels for every model, so only the features change
keep = (nc > NC_MIN) & (resid_var > 0)
vox = np.flatnonzero(keep)
print(f"voxels with noise ceiling > {NC_MIN}: {len(vox)}")

# == STEP 3: HELD-OUT PREDICTIONS FOR EACH LAYER == #

# same ridge refit as 11, but for every kept voxel with every layer
Y_cv = {}
for layer in LAYERS:
    Z_train = m[layer]["Z_train"].astype(np.float64)
    lam = m[layer]["lam"][vox]
    Y_cv[layer] = np.zeros((len(train_idx), len(vox)))
    for f in range(n_folds):
        tr = cv_fold != f
        va = cv_fold == f
        Zm = Z_train[tr].mean(axis=0)
        Ym = Y_train[tr][:, vox].mean(axis=0)
        U, s, Vt = np.linalg.svd(Z_train[tr] - Zm, full_matrices=False)
        UtY = U.T @ (Y_train[tr][:, vox] - Ym)
        ZvV = (Z_train[va] - Zm) @ Vt.T
        for l in np.unique(lam):
            cols = lam == l
            shrink = s / (s ** 2 + l)
            Y_cv[layer][np.ix_(va, np.flatnonzero(cols))] = ZvV @ (shrink[:, None] * UtY[:, cols]) + Ym[cols]
    print(f"  {layer}: refit on {n_folds} folds")

# composite = each voxel's column from its own best layer, same as 08
models = {}
for layer in LAYERS:
    models[layer] = {"cv": Y_cv[layer], "test": m[layer]["Y_pred"].astype(np.float64)[:, vox]}
cv_comp = np.zeros_like(Y_cv["layer1"])
for layer in LAYERS:
    cols = best_layer[vox] == layer
    cv_comp[:, cols] = Y_cv[layer][:, cols]
models["composite"] = {"cv": cv_comp, "test": comp["Y_pred"].astype(np.float64)[:, vox]}

# == STEP 4: FUNCTIONS (same as 11) == #

def whitener(resid, alpha):
    S = np.cov(resid, rowvar=False)
    Sigma = (1 - alpha) * S + alpha * np.diag(np.diag(S))
    evals, evecs = np.linalg.eigh(Sigma)
    return evecs / np.sqrt(evals)

def true_rank(Y_meas, Y_cand, M):
    # rank of the true candidate for each measured response (flat prior)
    A = Y_meas @ M
    B = Y_cand @ M
    log_lik = -0.5 * ((A ** 2).sum(axis=1)[:, None] + (B ** 2).sum(axis=1)[None, :] - 2 * A @ B.T)
    true = np.arange(len(A))
    return (log_lik > log_lik[true, true][:, None]).sum(axis=1) + 1

# == STEP 5: DECODE WITH EACH MODEL == #

Y_train_k = Y_train[:, vox]
Y_test_k = Y_test[:, vox]
ranks = {}
alpha_best = {}
for name, mod in models.items():
    resid = Y_train_k - mod["cv"]
    # pick alpha on the training folds, same as 11
    cv_top1 = np.zeros(len(ALPHAS))
    for f in range(n_folds):
        va = cv_fold == f
        for i, alpha in enumerate(ALPHAS):
            rank = true_rank(Y_train_k[va], mod["cv"][va], whitener(resid[~va], alpha))
            cv_top1[i] += np.mean(rank == 1) / n_folds
    alpha_best[name] = ALPHAS[cv_top1.argmax()]
    ranks[name] = true_rank(Y_test_k, mod["test"], whitener(resid, alpha_best[name]))
    print(f"  {name}: alpha = {alpha_best[name]:.1f}, training CV top-1 {100 * cv_top1.max():.1f}%")

# == STEP 6: BOOTSTRAP CIs == #

def metrics(rank):
    return np.array([np.mean(rank == 1), np.mean(rank <= TOP_K), np.median(rank)])

# same resampled test images for every model, so differences are paired
rng = np.random.default_rng(0)
boots = {name: [] for name in models}
diffs = {name: [] for name in models}
for _ in range(N_BOOT):
    i = rng.integers(0, n, n)
    comp_b = metrics(ranks["composite"][i])
    for name in models:
        b = metrics(ranks[name][i])
        boots[name].append(b)
        diffs[name].append(b[0] - comp_b[0])

rows = []
for name in models:
    est = metrics(ranks[name])
    lo, hi = np.percentile(np.array(boots[name]), [2.5, 97.5], axis=0)
    d_lo, d_hi = np.percentile(diffs[name], [2.5, 97.5])
    rows.append({"model": name, "alpha": alpha_best[name],
                 "top1": est[0], "top1_low": lo[0], "top1_high": hi[0],
                 "top5": est[1], "top5_low": lo[1], "top5_high": hi[1],
                 "median_rank": est[2], "median_rank_low": lo[2], "median_rank_high": hi[2],
                 "top1_minus_composite": est[0] - metrics(ranks["composite"])[0],
                 "diff_low": d_lo, "diff_high": d_hi})
out = pd.DataFrame(rows)
out.to_csv(DEC / f"{SUBJ}_single_layer_decoding.csv", index=False)

# == STEP 7: SUMMARY == #

print(f"\nChance: top-1 {100 / n:.1f}%, top-{TOP_K} {100 * TOP_K / n:.1f}%")
for r in rows:
    print(f"\n{r['model']} (alpha {r['alpha']:.1f}):")
    print(f"  top-1 accuracy: {100 * r['top1']:.1f}% [{100 * r['top1_low']:.1f}, {100 * r['top1_high']:.1f}]")
    print(f"  top-{TOP_K} accuracy: {100 * r['top5']:.1f}% [{100 * r['top5_low']:.1f}, {100 * r['top5_high']:.1f}]")
    print(f"  median rank: {r['median_rank']:.0f} [{r['median_rank_low']:.0f}, {r['median_rank_high']:.0f}]")
    if r["model"] != "composite":
        print(f"  top-1 minus composite: {100 * r['top1_minus_composite']:+.1f} [{100 * r['diff_low']:+.1f}, {100 * r['diff_high']:+.1f}]")
print(f"\nSaved to {DEC}")
