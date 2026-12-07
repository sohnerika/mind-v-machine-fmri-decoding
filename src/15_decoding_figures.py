"""
Written by: Brianna Quinn

What this code does:
* Makes the two Method 2 figures for the README and poster
* Figure 1: top-k accuracy (how often the true image is in the decoder's top
  k guesses) for k = 1 to 983, independent-voxel likelihood (09) vs
  full-covariance likelihood (11), with chance as a dashed line
* Figure 2: top-1 accuracy for each single layer and the composite model,
  with the 95% bootstrap CIs from 14 and chance as a dashed line

Inputs: results/decoding/resnet50/ (CSI1_decoding.csv,
        CSI1_decoding_covariance.csv, CSI1_single_layer_decoding.csv)
Outputs: results/decoding/resnet50/figures/ (topk_accuracy.png,
         single_layer_top1.png)
Run from the repo root: python src/15_decoding_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUBJ = "CSI1"
MODEL = "resnet50"
REPO = Path(__file__).resolve().parent.parent
DEC = REPO / "results" / "decoding" / MODEL
FIG = DEC / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#666666"
TEXT = "#191919"

plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRAY, "axes.labelcolor": TEXT,
                     "xtick.color": GRAY, "ytick.color": GRAY,
                     "axes.spines.top": False, "axes.spines.right": False})

# == STEP 1: LOAD RESULTS == #

indep = pd.read_csv(DEC / f"{SUBJ}_decoding.csv")
full = pd.read_csv(DEC / f"{SUBJ}_decoding_covariance.csv")
layers = pd.read_csv(DEC / f"{SUBJ}_single_layer_decoding.csv")
n = len(full)

# == STEP 2: FIGURE 1, TOP-K ACCURACY == #

# top-k accuracy = share of test images whose true image ranked k or better
k = np.arange(1, n + 1)
acc_full = np.array([np.mean(full["rank"] <= i) for i in k])
acc_indep = np.array([np.mean(indep["rank"] <= i) for i in k])

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(k, 100 * acc_full, color=BLUE, lw=2, label="Full noise covariance (11)")
ax.plot(k, 100 * acc_indep, color=ORANGE, lw=2, label="Independent voxels (09)")
ax.plot(k, 100 * k / n, color=GRAY, lw=1, ls="--", label="Chance")
ax.set_xscale("log")
ax.set_xlim(1, n)
ax.set_ylim(0, 100)
ax.set_xlabel("k (true image is in the top k guesses)")
ax.set_ylabel("Accuracy (%)")
ax.set_title(f"Top-k identification accuracy, {SUBJ}, {n} test images", color=TEXT, fontsize=11)
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
# label top-1 only, the headline number
ax.annotate(f"{100 * acc_full[0]:.1f}%", (1, 100 * acc_full[0]), xytext=(8, 8), textcoords="offset points", color=TEXT)
ax.annotate(f"{100 * acc_indep[0]:.1f}%", (1, 100 * acc_indep[0]), xytext=(8, 8), textcoords="offset points", color=TEXT)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.98))
fig.tight_layout()
fig.savefig(FIG / "topk_accuracy.png", dpi=200)
plt.close(fig)

# == STEP 3: FIGURE 2, TOP-1 BY LAYER == #

labels = ["Layer 1", "Layer 2", "Layer 3", "Layer 4", "Composite"]
top1 = 100 * layers["top1"].to_numpy()
err = np.vstack([top1 - 100 * layers["top1_low"], 100 * layers["top1_high"] - top1])

fig, ax = plt.subplots(figsize=(6, 4))
x = np.arange(len(labels))
ax.bar(x, top1, width=0.6, color=BLUE)
ax.errorbar(x, top1, yerr=err, fmt="none", ecolor=TEXT, elinewidth=1, capsize=4)
ax.axhline(100 / n, color=GRAY, lw=1, ls="--", label=f"Chance ({100 / n:.1f}%)")
ax.legend(frameon=False, loc="upper left")
for i, v in enumerate(top1):
    ax.text(i, err[1][i] + v + 0.4, f"{v:.1f}%", ha="center", va="bottom", color=TEXT, fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Top-1 accuracy (%)")
ax.set_ylim(0, max(top1 + err[1]) + 3)
ax.set_title("Top-1 identification by ResNet-50 layer (95% bootstrap CI)", color=TEXT, fontsize=11)
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(FIG / "single_layer_top1.png", dpi=200)
plt.close(fig)

print(f"Saved to {FIG}")
