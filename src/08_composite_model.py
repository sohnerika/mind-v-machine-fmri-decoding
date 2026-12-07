"""
Written by: Brianna Quinn

What this code does:
* Builds one composite encoding model for Method 2 (Bayesian decoding) out
  of the four single-layer models from 06_fit_encoding.py
* For each voxel, picks the ResNet-50 layer (layer1 to layer4) with the
  highest cross-validated score (cv_best), which only uses training images,
  so the test set plays no part in choosing layers
* Takes each voxel's predicted test responses (Y_pred) and residual
  variance (resid_var) from its chosen layer, giving one Y_pred and one
  resid_var for the decoder instead of four
* Prints how many voxels in each ROI chose each layer

Inputs: results/encoding/resnet50/ (CSI1_layer*_model.npz)
Outputs: results/decoding/resnet50/CSI1_composite_model.npz (Y_pred,
         resid_var, best_layer, cv_best, test_idx, roi_of_voxel)
Run from the repo root: python src/08_composite_model.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SUBJ = "CSI1"
MODEL = "resnet50"
LAYERS = ["layer1", "layer2", "layer3", "layer4"]

ROIS = ["EarlyVis", "LOC", "OPA", "PPA", "RSC"]
REPO = Path(__file__).resolve().parent.parent
ENC = REPO / "results" / "encoding" / MODEL
OUT = REPO / "results" / "decoding" / MODEL
OUT.mkdir(parents=True, exist_ok=True)

# == STEP 1: LOAD THE FOUR LAYER MODELS == #

m = {}
for layer in LAYERS:
    m[layer] = np.load(ENC / f"{SUBJ}_{layer}_model.npz")
test_idx = m["layer1"]["test_idx"]
roi_of_voxel = m["layer1"]["roi_of_voxel"]

# every layer model should cover the same test images and voxels, in the same order
for layer in LAYERS:
    assert np.array_equal(m[layer]["test_idx"], test_idx), f"{layer} has different test images"
    assert np.array_equal(m[layer]["roi_of_voxel"], roi_of_voxel), f"{layer} has different voxels"
n_vox = len(roi_of_voxel)
print(f"{SUBJ}: {len(test_idx)} test images, {n_vox} voxels")

# stack per-layer arrays: layer is the first axis
cv = np.stack([m[layer]["cv_best"] for layer in LAYERS])             # (layers, voxels)
Y_pred_all = np.stack([m[layer]["Y_pred"] for layer in LAYERS])      # (layers, images, voxels)
resid_all = np.stack([m[layer]["resid_var"] for layer in LAYERS])    # (layers, voxels)

# == STEP 2: PICK EACH VOXEL'S LAYER == #

# best layer = highest CV correlation on the training folds
best = cv.argmax(axis=0)        # index into LAYERS, one per voxel
cols = np.arange(n_vox)

# == STEP 3: BUILD THE COMPOSITE MODEL == #

# column v of Y_pred comes from voxel v's own best layer, same for resid_var
Y_pred = Y_pred_all[best, :, cols].T     # (images, voxels)
resid_var = resid_all[best, cols]
cv_best = cv[best, cols]

# spot check: one voxel per layer should match its layer's model exactly
for j, layer in enumerate(LAYERS):
    v = np.flatnonzero(best == j)
    if len(v) > 0:
        assert np.array_equal(Y_pred[:, v[0]], m[layer]["Y_pred"][:, v[0]])
        assert resid_var[v[0]] == m[layer]["resid_var"][v[0]]

np.savez(OUT / f"{SUBJ}_composite_model.npz",
         Y_pred=Y_pred.astype(np.float32), resid_var=resid_var,
         best_layer=np.array(LAYERS)[best], cv_best=cv_best,
         test_idx=test_idx, roi_of_voxel=roi_of_voxel)

# == STEP 4: SUMMARY == #

counts = pd.crosstab(roi_of_voxel, np.array(LAYERS)[best], rownames=["ROI"], colnames=["best_layer"])
counts = counts.reindex(index=ROIS, columns=LAYERS, fill_value=0)
print("\nVoxels whose best CV layer is each layer, rows = ROI:")
print(counts.to_string())
print(f"\nMedian CV r, composite: {np.median(cv_best):.3f}")
for j, layer in enumerate(LAYERS):
    print(f"Median CV r, {layer} only: {np.median(cv[j]):.3f}")
print(f"\nSaved to {OUT}")
