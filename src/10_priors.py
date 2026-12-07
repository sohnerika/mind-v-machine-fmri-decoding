"""
Written by: Brianna Quinn

What this code does:
* Compares priors for Method 2 (RQ2): does adding prior knowledge about
  which images are likely change identification accuracy?
* Uses the same composite model, noise ceiling filter and Gaussian
  likelihood as 09_decode.py
* Flat prior: p(s) = 1 / 983 for every test image
* Source prior: p(s) = P(source of s) / (number of test images from that
  source), where P(source) is each source's share of the TRAINING images
  (COCO, ImageNet, Scenes), so the test set is not used to build it
* Since the split is stratified by source, the source prior should come out
  almost exactly flat; this is a sanity check that the prior we built
  matches the uniform prior our test design implies
* Reports top-1 and top-5 accuracy, median rank, how often the decoded image
  comes from the right source, and top-1 accuracy by source for each prior
* Checks calibration: the average posterior on the decoded image (how sure
  the decoder is) vs. how often it is actually right; if it is much more
  sure than it is right, the likelihood is overconfident

Inputs: results/decoding/resnet50/CSI1_composite_model.npz
        results/y/ (CSI1_{ROI}.npy, CSI1_{ROI}_repeats.npy, CSI1_images.csv)
        results/split/CSI1_split.npz
Outputs: results/decoding/resnet50/CSI1_priors.csv (one row per prior)
Run from the repo root: python src/10_priors.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SUBJ = "CSI1"
MODEL = "resnet50"
ROIS = ["EarlyVis", "LOC", "OPA", "PPA", "RSC"]
REPO = Path(__file__).resolve().parent.parent
YDIR = REPO / "results" / "y"
SPLIT = REPO / "results" / "split" / f"{SUBJ}_split.npz"
DEC = REPO / "results" / "decoding" / MODEL
NC_MIN = 0.1 # same threshold as 06
TOP_K = 5

# == STEP 1: LOAD DATA == #

comp = np.load(DEC / f"{SUBJ}_composite_model.npz")
test_idx = comp["test_idx"]
Y_pred = comp["Y_pred"].astype(np.float64)   # (candidate images, voxels)
resid_var = comp["resid_var"]
train_idx = np.load(SPLIT)["train_idx"]

Ys = []
Rs = []
for roi in ROIS:
    Ys.append(np.load(YDIR / f"{SUBJ}_{roi}.npy").astype(np.float64))
    Rs.append(np.load(YDIR / f"{SUBJ}_{roi}_repeats.npy").astype(np.float64))
Y = np.hstack(Ys)
R = np.concatenate(Rs, axis=2)
Y_test = Y[test_idx]
images = pd.read_csv(YDIR / f"{SUBJ}_images.csv")
source = images["ImgType"].str.replace("rep_", "", regex=False).to_numpy()
src_test = source[test_idx]
n = len(test_idx)
print(f"{SUBJ}: {n} test images, {Y.shape[1]} voxels")

# == STEP 2: NOISE CEILING FILTER AND LIKELIHOOD (same as 09) == #

n_pres_test = images["n_presentations"].to_numpy()[test_idx]
var_noise = np.nanmean(np.nanvar(R, axis=1, ddof=1), axis=0)
var_signal = np.clip(1.0 - var_noise, 0, None)
den = var_signal + var_noise * np.mean(1.0 / n_pres_test)
nc = np.zeros_like(den)
good = den > 0
nc[good] = np.sqrt(var_signal[good] / den[good])

keep = (nc > NC_MIN) & (resid_var > 0)
sigma2 = resid_var[keep]
A = Y_test[:, keep] / np.sqrt(sigma2)
B = Y_pred[:, keep] / np.sqrt(sigma2)
sq_dist = (A ** 2).sum(axis=1)[:, None] + (B ** 2).sum(axis=1)[None, :] - 2 * A @ B.T
log_lik = -0.5 * sq_dist                      # rows = measured response, cols = candidate
print(f"voxels with noise ceiling > {NC_MIN}: {keep.sum()}")

# == STEP 3: PRIORS == #

priors = {}
priors["flat"] = np.full(n, np.log(1.0 / n))

# P(source) from the training images only
sources = ["coco", "imagenet", "scenes"]
p_source = {}
n_test_source = {}
for src in sources:
    p_source[src] = np.mean(source[train_idx] == src)
    n_test_source[src] = np.sum(src_test == src)

# spread each source's probability evenly over its test images
p_s = np.array([p_source[src] / n_test_source[src] for src in src_test])
p_s = p_s / p_s.sum()                         # tiny fix so it sums to exactly 1
priors["source"] = np.log(p_s)

print("\nSource shares, train vs test:")
for src in sources:
    print(f"  {src:9s} train {100 * p_source[src]:.2f}%  test {100 * n_test_source[src] / n:.2f}%")
gap = priors["source"].max() - priors["source"].min()
print(f"Largest log prior gap between any two images: {gap:.4f} nats")

# == STEP 4: DECODE WITH EACH PRIOR == #

true = np.arange(n)
rows = []
by_source = {}
for name, log_prior in priors.items():
    log_post = log_lik + log_prior[None, :]
    log_post = log_post - log_post.max(axis=1, keepdims=True)
    post = np.exp(log_post)
    post = post / post.sum(axis=1, keepdims=True)

    decoded = post.argmax(axis=1)
    p_true = post[true, true]
    rank = (post > p_true[:, None]).sum(axis=1) + 1

    rows.append({"prior": name,
                 "top1": np.mean(rank == 1),
                 "top5": np.mean(rank <= TOP_K),
                 "median_rank": np.median(rank),
                 "source_correct": np.mean(src_test[decoded] == src_test),
                 "confidence": post.max(axis=1).mean()})
    by_source[name] = pd.Series(rank == 1).groupby(src_test).mean()

# == STEP 5: SUMMARY == #

out = pd.DataFrame(rows)
out.to_csv(DEC / f"{SUBJ}_priors.csv", index=False)

print(f"\nChance: top-1 {100 / n:.1f}%, top-{TOP_K} {100 * TOP_K / n:.1f}%")
for r in rows:
    print(f"\n{r['prior']} prior:")
    print(f"  top-1 accuracy: {100 * r['top1']:.1f}%")
    print(f"  top-{TOP_K} accuracy: {100 * r['top5']:.1f}%")
    print(f"  median rank of true image: {r['median_rank']:.0f} of {n}")
    print(f"  decoded image from the right source: {100 * r['source_correct']:.1f}%")
    print(f"  average posterior on decoded image: {100 * r['confidence']:.1f}% (vs {100 * r['top1']:.1f}% top-1)")

print("\nTop-1 accuracy by image source:")
print((100 * pd.DataFrame(by_source)).round(1).to_string())
# == STEP 6: CALIBRATION == #

# the likelihood treats every voxel as independent, but voxel noise is
# correlated, so the same evidence gets counted many times and the posterior
# is too sharp; dividing the log likelihood by a temperature T softens it
# T does not change which image wins under the flat prior, only how sure
# the decoder is (diagnostic only, T is not tuned on the test set here)
print("\nCalibration, flat prior: log p(r | s) / T")
print(f"  {'T':>4s}  avg posterior on decoded image")
for T in [1, 10, 20, 50, 100]:
    log_post = log_lik / T + priors["flat"][None, :]
    log_post = log_post - log_post.max(axis=1, keepdims=True)
    post = np.exp(log_post)
    post = post / post.sum(axis=1, keepdims=True)
    print(f"  {T:4d}  {100 * post.max(axis=1).mean():.1f}%")
print(f"  top-1 accuracy (any T): {100 * rows[0]['top1']:.1f}%")

print(f"\nSaved to {DEC}")
