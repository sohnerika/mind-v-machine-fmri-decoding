"""
Written by: Brianna Quinn

What this code does:
* Adds an informative image prior to Method 2 (RQ2), on top of the
  full-covariance likelihood from 11_decode_covariance.py
* The prior is a Gaussian fit to the ResNet-50 features (PCA'd Z from 06) of
  the TRAINING images, so images whose features look like typical natural
  images get a higher prior; since PCA components are uncorrelated on the
  training images, the Gaussian is just a variance per component,
      log p(s) = -1/2 * sum_k (z_k(s) - mu_k)^2 / var_k + const
* Combines it with the likelihood using the alpha and T saved by 11 and a
  prior weight w,
      log p(s | r) = log p(r | s) / T + w * log p(s) + const
  w = 0 is the flat prior
* Picks the layer (layer3 or layer4), the number of PCs and w on the
  training images only: decodes each CV fold among its own images, with the
  noise covariance and the Gaussian both fit on the other folds
* Decodes the 983 test images with the flat prior and with the best
  Gaussian prior that has w > 0 (also chosen on training), to show what the
  prior does on the test set even if training CV picks w = 0
* Every test image is the right answer exactly once, so the true prior over
  candidates is flat; a prior that favors typical images gains on those and
  loses on the rest, so the prior can only help by making up for errors in
  the encoding model

Inputs: results/decoding/resnet50/CSI1_composite_model.npz
        results/decoding/resnet50/CSI1_noise_model.npz (from 11)
        results/encoding/resnet50/ (CSI1_layer*_model.npz, Z_train, Z_test, lam)
        results/y/ (CSI1_{ROI}.npy, CSI1_images.csv)
        results/split/CSI1_split.npz
Outputs: results/decoding/resnet50/CSI1_gaussian_prior_cv.csv (training CV
         score for every layer / PCs / w)
         results/decoding/resnet50/CSI1_gaussian_prior.csv (test results,
         flat vs chosen prior vs best prior with w > 0)
Run from the repo root: python src/12_gaussian_prior.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SUBJ = "CSI1"
MODEL = "resnet50"
LAYERS = ["layer1", "layer2", "layer3", "layer4"]
PRIOR_LAYERS = ["layer3", "layer4"]  # layers to try for the prior
ROIS = ["EarlyVis", "LOC", "OPA", "PPA", "RSC"]
REPO = Path(__file__).resolve().parent.parent
YDIR = REPO / "results" / "y"
ENC = REPO / "results" / "encoding" / MODEL
SPLIT = REPO / "results" / "split" / f"{SUBJ}_split.npz"
DEC = REPO / "results" / "decoding" / MODEL
TOP_K = 5
N_PCS = [10, 50, 100]                       # PCs in the Gaussian
WEIGHTS = [0, 0.1, 0.25, 0.5, 1, 2]         # prior weight w, 0 = flat

# == STEP 1: LOAD DATA == #

comp = np.load(DEC / f"{SUBJ}_composite_model.npz")
test_idx = comp["test_idx"]
Y_pred = comp["Y_pred"].astype(np.float64)   # (candidate images, voxels)
best_layer = comp["best_layer"]

noise = np.load(DEC / f"{SUBJ}_noise_model.npz")
keep = noise["keep"]
alpha = float(noise["alpha"])
T = float(noise["T_full"])
M_test = noise["M_full"]                     # whitener fit on all training residuals

split = np.load(SPLIT)
train_idx = split["train_idx"]
cv_fold = split["cv_fold"]
n_folds = len(np.unique(cv_fold))

Ys = []
for roi in ROIS:
    Ys.append(np.load(YDIR / f"{SUBJ}_{roi}.npy").astype(np.float64))
Y = np.hstack(Ys)
Y_train = Y[train_idx]
Y_test = Y[test_idx]
images = pd.read_csv(YDIR / f"{SUBJ}_images.csv")
n = len(test_idx)

Z_train = {}
Z_test = {}
for layer in LAYERS:
    m = np.load(ENC / f"{SUBJ}_{layer}_model.npz")
    Z_train[layer] = m["Z_train"].astype(np.float64)
    Z_test[layer] = m["Z_test"].astype(np.float64)
print(f"{SUBJ}: {len(train_idx)} train / {n} test images, {keep.sum()} voxels")
print(f"likelihood from 11: alpha = {alpha:.2f}, T = {T:.1f}")

# == STEP 2: HELD-OUT PREDICTIONS FOR THE TRAINING IMAGES (same as 11) == #

Y_cv = np.zeros_like(Y_train)
for layer in LAYERS:
    vox = np.flatnonzero(keep & (best_layer == layer))
    if len(vox) == 0:
        continue
    lam = np.load(ENC / f"{SUBJ}_{layer}_model.npz")["lam"][vox]
    for f in range(n_folds):
        tr = cv_fold != f
        va = cv_fold == f
        Zm = Z_train[layer][tr].mean(axis=0)
        Ym = Y_train[tr][:, vox].mean(axis=0)
        U, s, Vt = np.linalg.svd(Z_train[layer][tr] - Zm, full_matrices=False)
        UtY = U.T @ (Y_train[tr][:, vox] - Ym)
        ZvV = (Z_train[layer][va] - Zm) @ Vt.T
        for l in np.unique(lam):
            cols = lam == l
            shrink = s / (s ** 2 + l)
            Y_cv[np.ix_(va, vox[cols])] = ZvV @ (shrink[:, None] * UtY[:, cols]) + Ym[cols]
resid_cv = (Y_train - Y_cv)[:, keep]

# == STEP 3: FUNCTIONS == #

def whitener(resid, alpha):
    # same shrunk covariance as 11
    S = np.cov(resid, rowvar=False)
    Sigma = (1 - alpha) * S + alpha * np.diag(np.diag(S))
    evals, evecs = np.linalg.eigh(Sigma)
    return evecs / np.sqrt(evals)

def log_likelihood(Y_meas, Y_cand, M):
    A = Y_meas @ M
    B = Y_cand @ M
    sq_dist = (A ** 2).sum(axis=1)[:, None] + (B ** 2).sum(axis=1)[None, :] - 2 * A @ B.T
    return -0.5 * sq_dist

def gaussian_log_prior(Z_fit, Z_cand, k):
    # Gaussian on the first k PCs, fit on Z_fit, scored on the candidates
    mu = Z_fit[:, :k].mean(axis=0)
    var = Z_fit[:, :k].var(axis=0)
    log_p = -0.5 * (((Z_cand[:, :k] - mu) ** 2) / var).sum(axis=1)
    # normalize over the candidates so the prior sums to 1
    log_p = log_p - log_p.max()
    return log_p - np.log(np.exp(log_p).sum())

def score(log_lik, log_prior, w):
    # trial i's correct answer is candidate i
    log_post = log_lik / T + w * log_prior[None, :]
    log_post = log_post - log_post.max(axis=1, keepdims=True)
    post = np.exp(log_post)
    post = post / post.sum(axis=1, keepdims=True)
    true = np.arange(len(post))
    p_true = post[true, true]
    rank = (post > p_true[:, None]).sum(axis=1) + 1
    return post, rank, p_true

# == STEP 4: PICK LAYER, PCs AND w ON THE TRAINING IMAGES == #

# fold f's images are the candidates; the noise covariance and the Gaussian
# are both fit on the other folds, so nothing about fold f is used
fold_lik = []
for f in range(n_folds):
    va = cv_fold == f
    M = whitener(resid_cv[~va], alpha)
    fold_lik.append(log_likelihood(Y_train[va][:, keep], Y_cv[va][:, keep], M))

cv_rows = []
for layer in PRIOR_LAYERS:
    for k in N_PCS:
        for w in WEIGHTS:
            top1 = 0
            log_p = 0
            for f in range(n_folds):
                va = cv_fold == f
                log_prior = gaussian_log_prior(Z_train[layer][~va], Z_train[layer][va], k)
                post, rank, p_true = score(fold_lik[f], log_prior, w)
                top1 += np.mean(rank == 1) / n_folds
                log_p += np.mean(np.log(p_true + 1e-300)) / n_folds
            cv_rows.append({"layer": layer, "n_pcs": k, "w": w, "cv_top1": top1, "cv_log_p_true": log_p})
cv = pd.DataFrame(cv_rows)
cv.to_csv(DEC / f"{SUBJ}_gaussian_prior_cv.csv", index=False)

# best setting = highest training CV top-1 (w = 0 wins ties, so the prior has
# to actually help to be chosen)
cv_sorted = cv.sort_values(["cv_top1", "w"], ascending=[False, True])
best = cv_sorted.iloc[0]
print("\nTraining CV top-1, rows = layer / PCs, cols = prior weight w:")
print((100 * cv.pivot_table(index=["layer", "n_pcs"], columns="w", values="cv_top1")).round(1).to_string())
best_nonzero = cv_sorted[cv_sorted["w"] > 0].iloc[0]
print(f"\nChosen by training CV: {best['layer']}, {best['n_pcs']} PCs, w = {best['w']}")
print(f"Best with w > 0: {best_nonzero['layer']}, {best_nonzero['n_pcs']} PCs, w = {best_nonzero['w']}")

# == STEP 5: DECODE THE TEST IMAGES == #

log_lik = log_likelihood(Y_test[:, keep], Y_pred[:, keep], M_test)

rows = []
settings = [("flat", None), ("chosen by training CV", best), ("best with w > 0", best_nonzero)]
for name, b in settings:
    if b is None or b["w"] == 0:
        layer, k, w = "", 0, 0.0
        log_prior = np.zeros(n)
    else:
        layer, k, w = b["layer"], int(b["n_pcs"]), float(b["w"])
        log_prior = gaussian_log_prior(Z_train[layer], Z_test[layer], k)
    post, rank, p_true = score(log_lik, log_prior, w)
    rows.append({"prior": name, "layer": layer, "n_pcs": k, "w": w,
                 "top1": np.mean(rank == 1),
                 "top5": np.mean(rank <= TOP_K),
                 "median_rank": np.median(rank),
                 "confidence": post.max(axis=1).mean(),
                 "mean_log_p_true": np.mean(np.log(p_true + 1e-300))})
out = pd.DataFrame(rows)
out.to_csv(DEC / f"{SUBJ}_gaussian_prior.csv", index=False)

# == STEP 6: SUMMARY == #

print(f"\nTest images, chance top-1 {100 / n:.1f}%:")
for r in rows:
    print(f"\n{r['prior']} ({r['layer'] or 'no layer'}, {r['n_pcs']} PCs, w = {r['w']}):")
    print(f"  top-1 accuracy: {100 * r['top1']:.1f}%")
    print(f"  top-{TOP_K} accuracy: {100 * r['top5']:.1f}%")
    print(f"  median rank of true image: {r['median_rank']:.0f} of {n}")
    print(f"  average posterior on decoded image: {100 * r['confidence']:.1f}%")
    print(f"  average log posterior of true image: {r['mean_log_p_true']:.2f}")
print(f"\nSaved to {DEC}")
