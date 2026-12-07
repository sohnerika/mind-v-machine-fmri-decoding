"""
Written by: Brianna Quinn

What this code does:
* Puts 95% bootstrap confidence intervals on the Method 2 decoding results,
  the same image-level bootstrap as 07 (resample the 983 test images with
  replacement, 1000 times)
* Decoders compared: independent-voxel likelihood (09) and full-covariance
  likelihood (11), both with the flat prior, since 10 and 12 showed that
  neither prior changes accuracy
* Each test image's rank of the true image is already saved, so a bootstrap
  sample just recomputes top-1, top-5 and median rank on the resampled images
* Also bootstraps the paired difference (full covariance - independent) on
  the same resampled images, so the CI tells us whether the gain is real

Inputs: results/decoding/resnet50/ (CSI1_decoding.csv, CSI1_decoding_covariance.csv)
Outputs: results/decoding/resnet50/CSI1_decoding_bootstrap.csv (point
         estimate and 95% CI for each decoder, metric, and the difference)
Run from the repo root: python src/13_decoding_bootstrap.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SUBJ = "CSI1"
MODEL = "resnet50"
REPO = Path(__file__).resolve().parent.parent
DEC = REPO / "results" / "decoding" / MODEL
TOP_K = 5
N_BOOT = 1000 # same as 07

# == STEP 1: LOAD DATA == #

indep = pd.read_csv(DEC / f"{SUBJ}_decoding.csv")
full = pd.read_csv(DEC / f"{SUBJ}_decoding_covariance.csv")

# both files should list the same test images in the same order
assert np.array_equal(indep["row"], full["row"])
ranks = {"independent": indep["rank"].to_numpy(), "full covariance": full["rank"].to_numpy()}
n = len(indep)
print(f"{SUBJ}: {n} test images, {N_BOOT} bootstrap samples")

def metrics(rank):
    return {"top1": np.mean(rank == 1), f"top{TOP_K}": np.mean(rank <= TOP_K), "median_rank": np.median(rank)}

# == STEP 2: BOOTSTRAP == #

# resample test images with replacement, same images for both decoders
rng = np.random.default_rng(0)
boots = {"independent": [], "full covariance": [], "difference": []}
for _ in range(N_BOOT):
    i = rng.integers(0, n, n)
    a = metrics(ranks["independent"][i])
    b = metrics(ranks["full covariance"][i])
    boots["independent"].append(a)
    boots["full covariance"].append(b)
    boots["difference"].append({k: b[k] - a[k] for k in a})

# == STEP 3: CONFIDENCE INTERVALS == #

point = {"independent": metrics(ranks["independent"]), "full covariance": metrics(ranks["full covariance"])}
point["difference"] = {k: point["full covariance"][k] - point["independent"][k] for k in point["independent"]}

rows = []
for name in boots:
    b = pd.DataFrame(boots[name])
    for metric in b.columns:
        lo, hi = np.percentile(b[metric], [2.5, 97.5])
        rows.append({"decoder": name, "metric": metric, "estimate": point[name][metric], "ci_low": lo, "ci_high": hi})
out = pd.DataFrame(rows)
out.to_csv(DEC / f"{SUBJ}_decoding_bootstrap.csv", index=False)

# == STEP 4: SUMMARY == #

print(f"\nChance: top-1 {100 / n:.1f}%, top-{TOP_K} {100 * TOP_K / n:.1f}%")
for r in rows:
    if r["metric"] == "median_rank":
        print(f"  {r['decoder']:16s} median rank  {r['estimate']:6.1f} [{r['ci_low']:6.1f}, {r['ci_high']:6.1f}]")
    else:
        print(f"  {r['decoder']:16s} {r['metric']:12s} {100 * r['estimate']:6.1f}% [{100 * r['ci_low']:6.1f}, {100 * r['ci_high']:6.1f}]")
print(f"\nSaved to {DEC}")
