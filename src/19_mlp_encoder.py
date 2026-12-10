
"""
Written by: Erika Sohn

What this code does:
* Tests whether a neural network improves on ridge regression for predicting
  CSI1's voxel responses from the same ResNet-50 PCA features (Z_train / Z_test)
* In each of the 5 CV folds, fits ridge in closed form with each voxel's own
  lambda (the values chosen in 06), then trains an MLP on ridge's residuals:
  y_hat = ridge(z) + W2 ReLU(W1 z + b1) + b2, with a linear (identity) output
  and MSE loss
* The MLP's last layer starts at zero, so before training the model is exactly
  ridge; early stopping keeps the epoch with the best validation correlation,
  and falls back to ridge alone if the MLP never helps on held-out images
* Saves out-of-fold predictions for every training image, which the Bayesian
  decoder needs to estimate its noise covariance
* Scores the test set with the same r / noise ceiling as 06, comparing ridge
  and ridge + MLP built from the same 5 fold models

Inputs: results/encoding/resnet50/ (CSI1_<layer>_model.npz, CSI1_voxels.csv)
        results/y/ (CSI1_{ROI}.npy), results/split/CSI1_split.npz
Outputs: results/encoding/mlp/CSI1_<layer>_ridge_mlp.npz
Run from the repo root:
    python src/19_mlp_encoder.py                  full run
    python src/19_mlp_encoder.py --overfit-test   sanity check: the MLP should fit 50 images' residuals almost perfectly
    options: --wd, --lr, --hidden, --dropout to override the settings below
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

parser = argparse.ArgumentParser()
parser.add_argument("--overfit-test", action="store_true")
parser.add_argument("--wd", type=float, default=None) # override WEIGHT_DECAY
parser.add_argument("--lr", type=float, default=None) # override LR
parser.add_argument("--hidden", type=int, default=None) # override HIDDEN
parser.add_argument("--dropout", type=float, default=None) # override DROPOUT
args = parser.parse_args()

# == SETTINGS == #
LAYER = "layer3"
HIDDEN = 512
DROPOUT = 0.3
WEIGHT_DECAY = 1e-2
LR = 1e-4 # chosen by validation correlation on the CV folds (swept 1e-3, 1e-4, 1e-5)
BATCH = 256
MAX_EPOCHS = 300
PATIENCE = 20 # stop if validation correlation hasn't improved for this many epochs
SEED = 0
NC_MIN = 0.1
ROIS = ["EarlyVis", "LOC", "OPA", "PPA", "RSC"]
if args.wd is not None:
    WEIGHT_DECAY = args.wd
if args.lr is not None:
    LR = args.lr
if args.hidden is not None:
    HIDDEN = args.hidden
if args.dropout is not None:
    DROPOUT = args.dropout

REPO = Path(__file__).resolve().parent.parent
ENC = REPO / "results" / "encoding" / "resnet50"
OUT = REPO / "results" / "encoding" / "mlp"
OUT.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

# == STEP 1: LOAD DATA == #
m = np.load(ENC / f"CSI1_{LAYER}_model.npz")
split = np.load(REPO / "results" / "split" / "CSI1_split.npz")
train_idx, test_idx, cv_fold = split["train_idx"], split["test_idx"], split["cv_fold"]
assert np.array_equal(m["test_idx"], test_idx)

Z_train = m["Z_train"].astype(np.float64)
Z_test = m["Z_test"].astype(np.float64)
lam = m["lam"].astype(np.float64) # each voxel's ridge penalty, chosen by CV in 06
Y = np.hstack([np.load(REPO / "results" / "y" / f"CSI1_{r}.npy") for r in ROIS]).astype(np.float64)
Y_train, Y_test = Y[train_idx], Y[test_idx]
roi_of_voxel = m["roi_of_voxel"]

voxels = pd.read_csv(ENC / "CSI1_voxels.csv")
nc = voxels[voxels.layer == LAYER].sort_values("voxel")["nc"].to_numpy()
ok = nc > NC_MIN
print(f"{LAYER}: Z_train {Z_train.shape}, Z_test {Z_test.shape}, Y {Y.shape}, {ok.sum()} voxels with NC > {NC_MIN}")
print(f"settings: hidden {HIDDEN}, dropout {DROPOUT}, weight decay {WEIGHT_DECAY}, lr {LR}")


def colcorr(A, B):
    """Pearson r between matching columns of A and B (one r per voxel)."""
    A = A - A.mean(0)
    B = B - B.mean(0)
    den = np.sqrt((A * A).sum(0) * (B * B).sum(0))
    r = np.zeros(A.shape[1])
    good = den > 0
    r[good] = (A * B).sum(0)[good] / den[good]
    return r


# == STEP 2: RIDGE, FIT IN CLOSED FORM PER FOLD == #
def fit_ridge(Ztr, Ytr):
    """Ridge with each voxel's own lambda, solved through the SVD of Z (as in 06)."""
    Zm, Ym = Ztr.mean(0), Ytr.mean(0)
    U, s, Vt = np.linalg.svd(Ztr - Zm, full_matrices=False)
    UtY = U.T @ (Ytr - Ym)
    W = np.empty((Ztr.shape[1], Ytr.shape[1]))
    for value in np.unique(lam):
        cols = lam == value # all voxels that share this lambda
        W[:, cols] = Vt.T @ ((s / (s ** 2 + value))[:, None] * UtY[:, cols])
    return Zm, Ym, W


def ridge_predict(ridge, Z):
    Zm, Ym, W = ridge
    return (Z - Zm) @ W + Ym


# == STEP 3: THE NEURAL NETWORK CORRECTION == #
class Correction(nn.Module):
    def __init__(self, n_in, n_out, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(), # the nonlinearity
            nn.Dropout(dropout),
            nn.Linear(hidden, n_out), # linear (identity) output
        )
        nn.init.zeros_(self.net[-1].weight) # start at zero, so the model starts as exactly ridge
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        return self.net(z)


def train_correction(Ztr, Rtr, Zva, Yva, ridge_va, dropout, weight_decay):
    """Train the MLP on ridge's training residuals; early-stop on the validation
    correlation of ridge + correction. Returns the best model and its input scaling."""
    mu = Ztr.mean(0) # center each component with training stats only
    sd = Ztr.std() + 1e-6 # one shared scale, so the components keep their relative sizes
    Ztr_t = torch.from_numpy(((Ztr - mu) / sd).astype(np.float32))
    Zva_t = torch.from_numpy(((Zva - mu) / sd).astype(np.float32))
    Rtr_t = torch.from_numpy(Rtr.astype(np.float32))

    model = Correction(Ztr.shape[1], Rtr.shape[1], HIDDEN, dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    # the starting point is ridge alone (correction = 0); keep it unless the MLP beats it
    best_score = colcorr(ridge_va, Yva).mean()
    ridge_score, best_state, best_epoch, waited = best_score, copy.deepcopy(model.state_dict()), -1, 0
    n = len(Ztr_t)
    for epoch in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(n)
        for start in range(0, n, BATCH):
            batch = order[start:start + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Ztr_t[batch]), Rtr_t[batch]) # predict ridge's residuals
            loss.backward() # backpropagation
            opt.step()

        model.eval()
        with torch.no_grad():
            corr_va = model(Zva_t).numpy().astype(np.float64)
        score = colcorr(ridge_va + corr_va, Yva).mean() # mean validation r of ridge + correction
        if score > best_score:
            best_score, best_state, best_epoch, waited = score, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, (mu, sd), best_epoch, ridge_score, best_score


def correction_predict(model, scaler, Z):
    mu, sd = scaler
    with torch.no_grad():
        return model(torch.from_numpy(((Z - mu) / sd).astype(np.float32))).numpy().astype(np.float64)


# == SANITY CHECK: OVERFIT 50 IMAGES' RESIDUALS == #
if args.overfit_test:
    Zs, Ys = Z_train[:50], Y_train[:50]
    ridge = fit_ridge(Z_train, Y_train)
    Rs = Ys - ridge_predict(ridge, Zs)
    model, scaler, _, _, _ = train_correction(Zs, Rs, Zs, Ys, ridge_predict(ridge, Zs), dropout=0.0, weight_decay=0.0)
    mse = ((correction_predict(model, scaler, Zs) - Rs) ** 2).mean()
    print(f"overfit test: residual MSE on 50 images = {mse:.4f} (starting value {(Rs ** 2).mean():.4f}; should drop close to 0)")
    raise SystemExit

# == STEP 4: THE 5 CV FOLDS == #
n_folds = int(cv_fold.max()) + 1
Y_oof = np.zeros_like(Y_train) # ridge + MLP, out of fold, for every training image
Y_oof_ridge = np.zeros_like(Y_train) # ridge alone, out of fold
test_final, test_ridge = [], []
for f in range(n_folds):
    tr, va = cv_fold != f, cv_fold == f
    ridge = fit_ridge(Z_train[tr], Y_train[tr]) # ridge on this fold's training images only
    ridge_tr = ridge_predict(ridge, Z_train[tr])
    ridge_va = ridge_predict(ridge, Z_train[va])
    model, scaler, best_epoch, ridge_score, best_score = train_correction(
        Z_train[tr], Y_train[tr] - ridge_tr, Z_train[va], Y_train[va], ridge_va, DROPOUT, WEIGHT_DECAY)

    Y_oof_ridge[va] = ridge_va
    Y_oof[va] = ridge_va + correction_predict(model, scaler, Z_train[va])
    ridge_te = ridge_predict(ridge, Z_test)
    test_ridge.append(ridge_te)
    test_final.append(ridge_te + correction_predict(model, scaler, Z_test))
    print(f"  fold {f}: ridge validation r = {ridge_score:.3f}, ridge + MLP = {best_score:.3f}"
          f" (best epoch {best_epoch}{', kept ridge alone' if best_epoch < 0 else ''})")

Y_pred = np.mean(test_final, axis=0) # ridge + MLP, averaged over the 5 fold models
Y_pred_ridge = np.mean(test_ridge, axis=0) # ridge alone, averaged the same way

# == STEP 5: SCORE AND COMPARE == #
r_full = colcorr(m["Y_pred"].astype(np.float64), Y_test) # ridge from 06, fit on all training images
r_ridge = colcorr(Y_pred_ridge, Y_test)
r_final = colcorr(Y_pred, Y_test)
print(f"\nmedian r / noise ceiling on the test set ({LAYER}, voxels with NC > {NC_MIN}):")
print(f"{'ROI':8s} {'ridge (06)':>11s} {'ridge (folds)':>14s} {'ridge + MLP':>12s} {'MLP gain':>9s}")
for roi in ROIS:
    sel = (roi_of_voxel == roi) & ok
    a = np.median(r_full[sel] / nc[sel])
    b = np.median(r_ridge[sel] / nc[sel])
    c = np.median(r_final[sel] / nc[sel])
    print(f"{roi:8s} {a:11.3f} {b:14.3f} {c:12.3f} {c - b:+9.3f}")
win = (r_final[ok] > r_ridge[ok]).mean()
print(f"\nridge + MLP beats ridge (same folds) on {100 * win:.1f}% of voxels")

# == STEP 6: SAVE == #
out_file = OUT / f"CSI1_{LAYER}_ridge_mlp.npz"
np.savez(out_file,
         Y_pred=Y_pred.astype(np.float32), Y_pred_ridge=Y_pred_ridge.astype(np.float32),
         Y_oof=Y_oof.astype(np.float32), Y_oof_ridge=Y_oof_ridge.astype(np.float32),
         train_idx=train_idx, test_idx=test_idx, roi_of_voxel=roi_of_voxel,
         hidden=HIDDEN, dropout=DROPOUT, weight_decay=WEIGHT_DECAY, lr=LR, seed=SEED)
print(f"Saved to {out_file}")
