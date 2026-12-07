"""
Written by: Brianna Quinn

What this code does:
* Fixes the overconfident likelihood in 09_decode.py: 09 treats all voxels
  as independent, but neighboring voxels share noise, so the same evidence
  gets counted many times
* Gets held-out predictions for every training image by refitting each
  voxel's ridge (its own best layer from 08, its own lambda from 06) on the
  same CV folds as 06, so the residuals are out of sample
* Estimates the full voxel noise covariance S from those training
  residuals and shrinks it toward its diagonal D, since 1,423 voxels is a
  lot of covariances to estimate from 3,933 images,
      Sigma = (1 - alpha) S + alpha D
  alpha = 1 is the independent-voxel likelihood from 09; the likelihood is
      log p(r | s) = -1/2 (r - y_hat(s))^T Sigma^-1 (r - y_hat(s)) + const
* Picks alpha and a temperature T on the training images only: decodes each
  CV fold among its own images, with Sigma estimated from the other folds,
  keeps the alpha with the best top-1 accuracy, then the T that gives the
  true image the highest average log posterior,
      log p(s | r) = log p(r | s) / T + log p(s) + const
* Decodes the 983 test images with the old independent-voxel likelihood and
  the new full-covariance likelihood (flat prior) and compares them

Inputs: results/decoding/resnet50/CSI1_composite_model.npz
        results/encoding/resnet50/ (CSI1_layer*_model.npz, Z_train and lam)
        results/y/ (CSI1_{ROI}.npy, CSI1_{ROI}_repeats.npy, CSI1_images.csv)
        results/split/CSI1_split.npz
Outputs: results/decoding/resnet50/CSI1_noise_model.npz (kept voxels,
         whitening matrices, alpha, T, for the prior script)
         results/decoding/resnet50/CSI1_decoding_covariance.csv (one row per
         test image, same columns as CSI1_decoding.csv)
         results/decoding/resnet50/CSI1_noise_models.csv (one row per
         likelihood)
Run from the repo root: python src/11_decode_covariance.py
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
ALPHAS = np.arange(0.05, 1.0, 0.05) # shrinkage toward the diagonal to try
TEMPS = np.logspace(-1, 3, 41) # temperatures to try, 0.1 to 1000

# == STEP 1: LOAD DATA == #

comp = np.load(DEC / f"{SUBJ}_composite_model.npz")
test_idx = comp["test_idx"]
Y_pred = comp["Y_pred"].astype(np.float64)   # (candidate images, voxels)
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
print(f"{SUBJ}: {len(train_idx)} train / {n} test images, {Y.shape[1]} voxels")

# == STEP 2: NOISE CEILING FILTER (same as 09) == #

n_pres_test = images["n_presentations"].to_numpy()[test_idx]
var_noise = np.nanmean(np.nanvar(R, axis=1, ddof=1), axis=0)
var_signal = np.clip(1.0 - var_noise, 0, None)
den = var_signal + var_noise * np.mean(1.0 / n_pres_test)
nc = np.zeros_like(den)
good = den > 0
nc[good] = np.sqrt(var_signal[good] / den[good])

keep = (nc > NC_MIN) & (resid_var > 0)
print(f"voxels with noise ceiling > {NC_MIN}: {keep.sum()}")

# == STEP 3: HELD-OUT PREDICTIONS FOR THE TRAINING IMAGES == #

# same ridge as 06 (SVD of the centered Z), but each fold is predicted by a
# model that never saw it, using each voxel's own layer and lambda
Y_cv = np.zeros_like(Y_train)
for layer in LAYERS:
    vox = np.flatnonzero(keep & (best_layer == layer))
    if len(vox) == 0:
        continue
    m = np.load(ENC / f"{SUBJ}_{layer}_model.npz")
    Z_train = m["Z_train"].astype(np.float64)
    lam = m["lam"][vox]
    for f in range(n_folds):
        tr = cv_fold != f
        va = cv_fold == f
        Zm = Z_train[tr].mean(axis=0)
        Ym = Y_train[tr][:, vox].mean(axis=0)
        U, s, Vt = np.linalg.svd(Z_train[tr] - Zm, full_matrices=False)
        UtY = U.T @ (Y_train[tr][:, vox] - Ym)
        ZvV = (Z_train[va] - Zm) @ Vt.T
        # voxels that share a lambda share the same shrinkage
        for l in np.unique(lam):
            cols = lam == l
            shrink = s / (s ** 2 + l)
            Y_cv[np.ix_(va, vox[cols])] = ZvV @ (shrink[:, None] * UtY[:, cols]) + Ym[cols]
    print(f"  {layer}: {len(vox)} voxels refit on {n_folds} folds")

resid_cv = (Y_train - Y_cv)[:, keep]          # held-out training residuals

# == STEP 4: NOISE MODEL FUNCTIONS == #

def whitener(resid, alpha):
    # returns a matrix M so that ||(r - y_hat) M||^2 is the Mahalanobis distance
    S = np.cov(resid, rowvar=False)
    Sigma = (1 - alpha) * S + alpha * np.diag(np.diag(S))
    evals, evecs = np.linalg.eigh(Sigma)
    return evecs / np.sqrt(evals)             # Sigma^-1 = M M^T

def log_likelihood(Y_meas, Y_cand, M):
    # rows = measured response, cols = candidate
    A = Y_meas @ M
    B = Y_cand @ M
    sq_dist = (A ** 2).sum(axis=1)[:, None] + (B ** 2).sum(axis=1)[None, :] - 2 * A @ B.T
    return -0.5 * sq_dist

def posterior(log_lik, T):
    # flat prior, so the prior term cancels when each row is normalized
    log_post = log_lik / T
    log_post = log_post - log_post.max(axis=1, keepdims=True)
    post = np.exp(log_post)
    return post / post.sum(axis=1, keepdims=True)

# == STEP 5: PICK ALPHA AND T ON THE TRAINING IMAGES == #

# decode each CV fold among its own images, with the noise model estimated
# from the other folds' residuals, so the scored trials never touch it
cv_top1 = np.zeros(len(ALPHAS))
for f in range(n_folds):
    va = cv_fold == f
    for i, alpha in enumerate(ALPHAS):
        log_lik = log_likelihood(Y_train[va][:, keep], Y_cv[va][:, keep], whitener(resid_cv[~va], alpha))
        cv_top1[i] += np.mean(log_lik.argmax(axis=1) == np.arange(va.sum())) / n_folds
alpha_best = ALPHAS[cv_top1.argmax()]

print("\nTraining CV top-1 accuracy by shrinkage alpha:")
for alpha, acc in zip(ALPHAS, cv_top1):
    print(f"  alpha {alpha:.2f}: {100 * acc:.1f}%")

# alpha = 1 is the independent-voxel likelihood from 09
noise_models = {"independent": 1.0, "full covariance": alpha_best}
T_best = {}
for name, alpha in noise_models.items():
    score = np.zeros(len(TEMPS))
    for f in range(n_folds):
        va = cv_fold == f
        log_lik = log_likelihood(Y_train[va][:, keep], Y_cv[va][:, keep], whitener(resid_cv[~va], alpha))
        for i, T in enumerate(TEMPS):
            p_true = np.diag(posterior(log_lik, T))
            score[i] += np.mean(np.log(p_true + 1e-300)) / n_folds
    T_best[name] = TEMPS[score.argmax()]
    print(f"{name} (alpha {alpha:.2f}): T = {T_best[name]:.1f} (training CV)")

# == STEP 6: DECODE THE TEST IMAGES == #

true = np.arange(n)
rows = []
Ms = {}
for name, alpha in noise_models.items():
    M = whitener(resid_cv, alpha)             # now use all training residuals
    Ms[name] = M
    log_lik = log_likelihood(Y_test[:, keep], Y_pred[:, keep], M)
    for T in [1.0, T_best[name]]:
        post = posterior(log_lik, T)
        decoded = post.argmax(axis=1)
        p_true = post[true, true]
        rank = (post > p_true[:, None]).sum(axis=1) + 1
        rows.append({"likelihood": name, "alpha": alpha, "T": T,
                     "top1": np.mean(rank == 1),
                     "top5": np.mean(rank <= TOP_K),
                     "median_rank": np.median(rank),
                     "confidence": post.max(axis=1).mean(),
                     "mean_log_p_true": np.mean(np.log(p_true + 1e-300))})
    if name == "full covariance":
        out_rank, out_dec, out_p = rank, decoded, p_true

# == STEP 7: SAVE AND SUMMARY == #

summary = pd.DataFrame(rows)
summary.to_csv(DEC / f"{SUBJ}_noise_models.csv", index=False)

test_rows = images.iloc[test_idx].reset_index(drop=True)
out = pd.DataFrame({
    "row": test_rows["row"], "image": test_rows["image"],
    "source": test_rows["ImgType"].str.replace("rep_", "", regex=False),
    "decoded_row": test_rows["row"].to_numpy()[out_dec], "decoded_image": test_rows["image"].to_numpy()[out_dec],
    "rank": out_rank, "p_true": out_p})
out.to_csv(DEC / f"{SUBJ}_decoding_covariance.csv", index=False)

np.savez(DEC / f"{SUBJ}_noise_model.npz", keep=keep,
         M_independent=Ms["independent"], M_full=Ms["full covariance"],
         alpha=alpha_best, T_independent=T_best["independent"], T_full=T_best["full covariance"])

print(f"\nChance: top-1 {100 / n:.1f}%, top-{TOP_K} {100 * TOP_K / n:.1f}%")
for r in rows:
    print(f"\n{r['likelihood']} likelihood, alpha = {r['alpha']:.2f}, T = {r['T']:.1f}:")
    print(f"  top-1 accuracy: {100 * r['top1']:.1f}%")
    print(f"  top-{TOP_K} accuracy: {100 * r['top5']:.1f}%")
    print(f"  median rank of true image: {r['median_rank']:.0f} of {n}")
    print(f"  average posterior on decoded image: {100 * r['confidence']:.1f}%")
    print(f"  average log posterior of true image: {r['mean_log_p_true']:.2f}")

print("\nTop-1 accuracy by image source (full covariance):")
print((100 * (out["rank"] == 1).groupby(out["source"]).mean()).round(1).to_string())
print(f"\nSaved to {DEC}")
