"""
Written by: Brianna Quinn

What this code does:
* Runs Method 2, Bayesian image identification: given CSI1's measured
  brain response to a test image, picks which of the 983 test images
  produced it (chance top-1 = 1 / 983, about 0.1%)
* Uses the composite encoding model from 08_composite_model.py, so each
  voxel's predicted response comes from its own best CV layer
* Keeps only voxels with noise ceiling > 0.1, the same filter as 06, with
  the noise ceiling computed the same way as in 06
* Scores every candidate image s by its log posterior,
      log p(s | r) = log p(r | s) + log p(s) + const
  where the likelihood assumes independent Gaussian noise per voxel, with
  variance = that voxel's training residual variance
      log p(r | s) = -1/2 * sum_v (r_v - y_hat_v(s))^2 / sigma_v^2 + const
* Uses a flat prior here (every image equally likely), so the posterior is
  proportional to the likelihood
* Reports top-1 and top-5 accuracy and the rank of the correct image

Inputs: results/decoding/resnet50/CSI1_composite_model.npz
        results/y/ (CSI1_{ROI}.npy, CSI1_{ROI}_repeats.npy, CSI1_images.csv)
Outputs: results/decoding/resnet50/CSI1_decoding.csv (one row per test
         image: true image, decoded image, rank of the true image, and its
         posterior probability)
Run from the repo root: python src/09_decode.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SUBJ = "CSI1"
MODEL = "resnet50"
ROIS = ["EarlyVis", "LOC", "OPA", "PPA", "RSC"]
REPO = Path(__file__).resolve().parent.parent
YDIR = REPO / "results" / "y"
DEC = REPO / "results" / "decoding" / MODEL
NC_MIN = 0.1 # same threshold as 06
TOP_K = 5

# == STEP 1: LOAD DATA == #

comp = np.load(DEC / f"{SUBJ}_composite_model.npz")
test_idx = comp["test_idx"]
roi_of_voxel = comp["roi_of_voxel"]
Y_pred = comp["Y_pred"].astype(np.float64)   # (candidate images, voxels)
resid_var = comp["resid_var"]

# measured responses, ROIs side by side in the same order as 06
Ys = []
Rs = []
for roi in ROIS:
    Ys.append(np.load(YDIR / f"{SUBJ}_{roi}.npy").astype(np.float64))
    Rs.append(np.load(YDIR / f"{SUBJ}_{roi}_repeats.npy").astype(np.float64))
Y = np.hstack(Ys)
R = np.concatenate(Rs, axis=2)
Y_test = Y[test_idx]                          # (measured responses, voxels)
images = pd.read_csv(YDIR / f"{SUBJ}_images.csv")
n = len(test_idx)
print(f"{SUBJ}: {n} test images, {Y.shape[1]} voxels")

# == STEP 2: NOISE CEILING FILTER == #

# same noise ceiling as 06: noise variance from the repeated images,
# total single-trial variance = 1 since Y is z-scored within session
n_pres_test = images["n_presentations"].to_numpy()[test_idx]
var_noise = np.nanmean(np.nanvar(R, axis=1, ddof=1), axis=0)
var_signal = np.clip(1.0 - var_noise, 0, None)
den = var_signal + var_noise * np.mean(1.0 / n_pres_test)
nc = np.zeros_like(den)
good = den > 0
nc[good] = np.sqrt(var_signal[good] / den[good])

keep = (nc > NC_MIN) & (resid_var > 0)
Y_pred = Y_pred[:, keep]
Y_test = Y_test[:, keep]
sigma2 = resid_var[keep]
print(f"voxels with noise ceiling > {NC_MIN}: {keep.sum()}")

# == STEP 3: LIKELIHOOD == #

# dividing each voxel by its noise sd turns the sum above into a plain
# squared distance between measured response i and predicted response j
# ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b, done for all pairs at once
A = Y_test / np.sqrt(sigma2)
B = Y_pred / np.sqrt(sigma2)
sq_dist = (A ** 2).sum(axis=1)[:, None] + (B ** 2).sum(axis=1)[None, :] - 2 * A @ B.T
log_lik = -0.5 * sq_dist                      # rows = measured response, cols = candidate

# == STEP 4: POSTERIOR (FLAT PRIOR) == #

log_prior = np.full(n, np.log(1.0 / n))       # p(s) = 1 / 983 for every candidate
log_post = log_lik + log_prior[None, :]

# normalize each row so the posterior sums to 1
# subtract the row max first so exp() doesn't underflow to 0
log_post = log_post - log_post.max(axis=1, keepdims=True)
post = np.exp(log_post)
post = post / post.sum(axis=1, keepdims=True)

# == STEP 5: SCORE == #

# trial i's correct answer is candidate i (same test image)
true = np.arange(n)
decoded = post.argmax(axis=1)
p_true = post[true, true]
# rank 1 = the true image had the highest posterior
rank = (post > p_true[:, None]).sum(axis=1) + 1

top1 = np.mean(rank == 1)
topk = np.mean(rank <= TOP_K)
print(f"\nFlat prior:")
print(f"  top-1 accuracy: {100 * top1:.1f}% (chance {100 / n:.1f}%)")
print(f"  top-{TOP_K} accuracy: {100 * topk:.1f}% (chance {100 * TOP_K / n:.1f}%)")
print(f"  median rank of true image: {np.median(rank):.0f} of {n}")

rows = images.iloc[test_idx].reset_index(drop=True)
out = pd.DataFrame({
    "row": rows["row"], "image": rows["image"], "source": rows["ImgType"].str.replace("rep_", "", regex=False),
    "decoded_row": rows["row"].to_numpy()[decoded], "decoded_image": rows["image"].to_numpy()[decoded],
    "rank": rank, "p_true": p_true})
out.to_csv(DEC / f"{SUBJ}_decoding.csv", index=False)

print("\nTop-1 accuracy by image source:")
print((100 * (out["rank"] == 1).groupby(out["source"]).mean()).round(1).to_string())
print(f"\nSaved to {DEC}")
