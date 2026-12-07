"""
Written by: Brianna Quinn

What this code does:
* RQ3: checks whether CNN-based predictions and actual voxel responses are
  linked more strongly at their extremes than a Gaussian (linear) model
  implies, using copulas
* For every voxel with noise ceiling > 0.1 and every ResNet-50 layer, takes
  the 983 test-image pairs (predicted response from 06, actual response)
* Rank-transforms both into pseudo-observations u, v in (0, 1), so only how
  the two move together is left, not their individual distributions
* Fits five copula families by maximum likelihood:
      Gaussian (no tail dependence), Student-t (both tails),
      Clayton (lower tail), Gumbel (upper tail), Frank (no tail dependence)
* Picks each voxel's best family by AIC = 2k - 2 log L, and reports the
  tail dependence implied by the fit (lambda_U, lambda_L) along with a
  model-free check: how often both values are in their top (or bottom) 5%
  together, compared with what the voxel's fitted Gaussian copula predicts
  (a symmetric Gaussian gives the same rate in both tails)
* Voxels with Kendall's tau <= 0 are skipped, since Clayton and Gumbel only
  model positive dependence

Inputs: results/encoding/resnet50/ (CSI1_layer*_model.npz, Y_pred)
        results/y/ (CSI1_{ROI}.npy, CSI1_{ROI}_repeats.npy, CSI1_images.csv)
Outputs: results/copulas/resnet50/CSI1_copula_voxels.csv (one row per voxel
         and layer: AIC of each family, best family, tail dependence)
         results/copulas/resnet50/CSI1_copula_summary.csv (one row per ROI
         and layer)
Run from src/: python 16_copulas.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

SUBJ = "CSI1"
MODEL = "resnet50"
LAYERS = ["layer1", "layer2", "layer3", "layer4"]
ROIS = ["EarlyVis", "LOC", "OPA", "PPA", "RSC"]
FAMILIES = ["gaussian", "student_t", "clayton", "gumbel", "frank"]
N_PARAMS = {"gaussian": 1, "student_t": 2, "clayton": 1, "gumbel": 1, "frank": 1}
REPO = Path(__file__).resolve().parent.parent
YDIR = REPO / "results" / "y"
ENC = REPO / "results" / "encoding" / MODEL
OUT = REPO / "results" / "copulas" / MODEL
OUT.mkdir(parents=True, exist_ok=True)
NC_MIN = 0.1 # same threshold as 06
Q_TAIL = 0.95 # empirical tail check: top / bottom 5%

# == STEP 1: LOAD DATA == #

m = {}
for layer in LAYERS:
    m[layer] = np.load(ENC / f"{SUBJ}_{layer}_model.npz")
test_idx = m["layer1"]["test_idx"]
roi_of_voxel = m["layer1"]["roi_of_voxel"]

Ys = []
Rs = []
for roi in ROIS:
    Ys.append(np.load(YDIR / f"{SUBJ}_{roi}.npy").astype(np.float64))
    Rs.append(np.load(YDIR / f"{SUBJ}_{roi}_repeats.npy").astype(np.float64))
Y_test = np.hstack(Ys)[test_idx]
R = np.concatenate(Rs, axis=2)
images = pd.read_csv(YDIR / f"{SUBJ}_images.csv")
n = len(test_idx)

# == STEP 2: NOISE CEILING FILTER (same as 06) == #

n_pres_test = images["n_presentations"].to_numpy()[test_idx]
var_noise = np.nanmean(np.nanvar(R, axis=1, ddof=1), axis=0)
var_signal = np.clip(1.0 - var_noise, 0, None)
den = var_signal + var_noise * np.mean(1.0 / n_pres_test)
nc = np.zeros_like(den)
good = den > 0
nc[good] = np.sqrt(var_signal[good] / den[good])
vox = np.flatnonzero(nc > NC_MIN)
print(f"{SUBJ}: {n} test images, {len(vox)} voxels with noise ceiling > {NC_MIN}")

# == STEP 3: COPULA LOG DENSITIES == #

# each takes pseudo-observations u, v and returns the log density per pair
def log_gaussian(u, v, rho):
    x = stats.norm.ppf(u)
    y = stats.norm.ppf(v)
    return -0.5 * np.log(1 - rho ** 2) - (rho ** 2 * (x ** 2 + y ** 2) - 2 * rho * x * y) / (2 * (1 - rho ** 2))

def log_student_t(u, v, rho, nu):
    # bivariate t density divided by the two univariate t densities
    x = stats.t.ppf(u, nu)
    y = stats.t.ppf(v, nu)
    log_norm = gammaln((nu + 2) / 2) + gammaln(nu / 2) - 2 * gammaln((nu + 1) / 2)
    joint = -0.5 * np.log(1 - rho ** 2) - (nu + 2) / 2 * np.log1p((x ** 2 + y ** 2 - 2 * rho * x * y) / (nu * (1 - rho ** 2)))
    margins = (nu + 1) / 2 * (np.log1p(x ** 2 / nu) + np.log1p(y ** 2 / nu))
    return log_norm + joint + margins

def log_clayton(u, v, theta):
    return (np.log1p(theta) - (1 + theta) * (np.log(u) + np.log(v))
            - (2 + 1 / theta) * np.log(u ** -theta + v ** -theta - 1))

def log_gumbel(u, v, theta):
    x = -np.log(u)
    y = -np.log(v)
    s = x ** theta + y ** theta
    A = s ** (1 / theta)
    return (-A - np.log(u) - np.log(v) + (theta - 1) * (np.log(x) + np.log(y))
            + (-2 + 1 / theta) * np.log(s) + np.log(A + theta - 1))

def log_frank(u, v, theta):
    a = -np.expm1(-theta)                     # 1 - e^-theta
    num = np.log(theta * a) - theta * (u + v)
    den = a - (-np.expm1(-theta * u)) * (-np.expm1(-theta * v))
    return num - 2 * np.log(den)

# == STEP 4: FIT ONE VOXEL == #

def fit(u, v, tau):
    # maximum likelihood for each family; returns max log-likelihood and parameters
    res = {}
    r = minimize_scalar(lambda p: -log_gaussian(u, v, p).sum(), bounds=(-0.99, 0.99), method="bounded")
    res["gaussian"] = (-r.fun, r.x, np.nan)
    # Student-t: rho from Kendall's tau (standard for elliptical copulas), nu by maximum likelihood
    rho_t = np.sin(np.pi * tau / 2)
    r = minimize_scalar(lambda ln: -log_student_t(u, v, rho_t, np.exp(ln)).sum(), bounds=(np.log(2), np.log(200)), method="bounded")
    res["student_t"] = (-r.fun, rho_t, np.exp(r.x))
    r = minimize_scalar(lambda p: -log_clayton(u, v, p).sum(), bounds=(1e-4, 30), method="bounded")
    res["clayton"] = (-r.fun, r.x, np.nan)
    r = minimize_scalar(lambda p: -log_gumbel(u, v, p).sum(), bounds=(1.0001, 30), method="bounded")
    res["gumbel"] = (-r.fun, r.x, np.nan)
    r = minimize_scalar(lambda p: -log_frank(u, v, p).sum(), bounds=(1e-4, 60), method="bounded")
    res["frank"] = (-r.fun, r.x, np.nan)
    return res

def tail_dependence(family, p1, p2):
    # (lambda_U, lambda_L) implied by the fitted family
    if family == "student_t":
        lam = 2 * stats.t.cdf(-np.sqrt((p2 + 1) * (1 - p1) / (1 + p1)), p2 + 1)
        return lam, lam
    if family == "clayton":
        return 0.0, 2 ** (-1 / p1)
    if family == "gumbel":
        return 2 - 2 ** (1 / p1), 0.0
    return 0.0, 0.0                           # Gaussian and Frank have none

def gaussian_tail(rho):
    # P(V > q | U > q) under a Gaussian copula with correlation rho
    z = stats.norm.ppf(Q_TAIL)
    both = stats.multivariate_normal.cdf([-z, -z], mean=[0, 0], cov=[[1, rho], [rho, 1]])
    return both / (1 - Q_TAIL)

# == STEP 5: FIT EVERY VOXEL AND LAYER == #

# Clayton and Gumbel can overflow at extreme parameters while the optimizer searches
np.seterr(over="ignore", divide="ignore", invalid="ignore")
rows = []
skipped = 0
for layer in LAYERS:
    Y_pred = m[layer]["Y_pred"].astype(np.float64)
    for v_i in vox:
        # rank-transform: each value becomes its rank / (n + 1)
        u = stats.rankdata(Y_pred[:, v_i]) / (n + 1)
        v = stats.rankdata(Y_test[:, v_i]) / (n + 1)
        tau = stats.kendalltau(u, v).statistic
        if tau <= 0:
            skipped += 1
            continue
        res = fit(u, v, tau)
        aic = {f: 2 * N_PARAMS[f] - 2 * res[f][0] for f in FAMILIES}
        best = min(aic, key=aic.get)
        lam_u, lam_l = tail_dependence(best, res[best][1], res[best][2])
        row = {"layer": layer, "voxel": v_i, "ROI": roi_of_voxel[v_i], "tau": tau,
               "best": best, "lambda_U": lam_u, "lambda_L": lam_l,
               "t_nu": res["student_t"][2],
               "emp_upper": np.mean(v[u > Q_TAIL] > Q_TAIL),
               "emp_lower": np.mean(v[u < 1 - Q_TAIL] < 1 - Q_TAIL),
               "gauss_tail": gaussian_tail(res["gaussian"][1])}
        for f in FAMILIES:
            row[f"aic_{f}"] = aic[f]
        rows.append(row)
    print(f"  {layer}: fit")

vox_df = pd.DataFrame(rows)
vox_df["gauss_minus_best"] = vox_df["aic_gaussian"] - vox_df[[f"aic_{f}" for f in FAMILIES]].min(axis=1)
vox_df.to_csv(OUT / f"{SUBJ}_copula_voxels.csv", index=False)
print(f"skipped {skipped} voxel-layer pairs with tau <= 0")

# == STEP 6: SUMMARY BY ROI AND LAYER == #

summ = []
for (layer, roi), g in vox_df.groupby(["layer", "ROI"]):
    row = {"layer": layer, "ROI": roi, "n_voxels": len(g), "median_tau": g["tau"].median()}
    for f in FAMILIES:
        row[f"pct_{f}"] = np.mean(g["best"] == f)
    # a difference of 2 AIC or less is usually treated as no real difference
    row["pct_gaussian_within_2"] = np.mean(g["gauss_minus_best"] <= 2)
    row["median_lambda_U"] = g["lambda_U"].median()
    row["median_lambda_L"] = g["lambda_L"].median()
    row["mean_emp_upper"] = g["emp_upper"].mean()
    row["mean_emp_lower"] = g["emp_lower"].mean()
    row["mean_gauss_tail"] = g["gauss_tail"].mean()
    summ.append(row)
summary = pd.DataFrame(summ)
summary["ROI"] = pd.Categorical(summary["ROI"], ROIS)
summary = summary.sort_values(["ROI", "layer"]).reset_index(drop=True)
summary.to_csv(OUT / f"{SUBJ}_copula_summary.csv", index=False)

print("\nBest copula family by AIC, % of voxels (all layers):")
print((100 * pd.crosstab(vox_df["ROI"], vox_df["best"], normalize="index")).round(0).reindex(ROIS).to_string())
print(f"\nGaussian within 2 AIC of the best family: {100 * np.mean(vox_df['gauss_minus_best'] <= 2):.0f}% of voxel-layer pairs")
print(f"\nTail check, % of times both values are in their top / bottom {100 * (1 - Q_TAIL):.0f}% together:")
print(f"(independence = {100 * (1 - Q_TAIL):.0f}%; gauss = what each voxel's fitted Gaussian copula predicts, same in both tails)")
print((100 * vox_df.groupby("ROI")[["emp_upper", "emp_lower", "gauss_tail"]].mean()).round(1).reindex(ROIS).to_string())
print(f"\nSaved to {OUT}")
