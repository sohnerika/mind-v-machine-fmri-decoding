"""
Written by: Erika Sohn

What this code does:
* Makes figures for the encoding results (Method 1), using only saved CSVs,
  so it never reruns the models
* Figure 1: median r / noise ceiling by layer, one line per ROI (Table 1)
* Figure 2: distribution of r / noise ceiling across voxels, one row per ROI
  at its best layer, with the share of voxels above their noise ceiling
* Figure 3: paired layer differences with 95% bootstrap CIs, one row per
  ROI (Table 2); open markers show differences whose CI includes 0

Inputs: results/encoding/resnet50/CSI1_summary.csv
        results/encoding/resnet50/CSI1_voxels.csv
        results/encoding/resnet50/CSI1_table2_bootstrap.csv
Outputs: results/encoding/resnet50/figures/ (layer_profile.png,
         voxel_distribution.png, layer_differences.png)
Run from the repo root: python src/17_encoding_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
ENC = REPO / "results" / "encoding" / "resnet50"
FIG = ENC / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ROIS = ["EarlyVis", "LOC", "OPA", "PPA", "RSC"]
LAYERS = ["layer1", "layer2", "layer3", "layer4"]
LABELS = ["Layer 1", "Layer 2", "Layer 3", "Layer 4"]
# colors from the ResNet diagram: EarlyVis blue (layer 1), LOC orange (layers 2-3),
# scene areas green (layer 4), light to dark
COLORS = {"EarlyVis": "#3D78B8", "LOC": "#CC6A2C", "OPA": "#86BB78",
          "PPA": "#5BA04A", "RSC": "#2E6B28"}
INK = "#333333"
NC_MIN = 0.1

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "font.size": 10,
})

# == FIGURE 1: LAYER PROFILE (TABLE 1) == #

summary = pd.read_csv(ENC / "CSI1_summary.csv")
table = summary.pivot(index="ROI", columns="layer", values="median_r_over_nc").loc[ROIS, LAYERS]

fig, ax = plt.subplots(figsize=(6, 4.2))
x = range(len(LAYERS))
for roi in ROIS:
    y = table.loc[roi].to_numpy()
    ax.plot(x, y, marker="o", markersize=5, color=COLORS[roi], label=roi, linewidth=1.8)
    best = y.argmax()
    # mark each ROI's best layer with a larger, outlined point
    ax.scatter(best, y[best], s=120, facecolors="none", edgecolors=COLORS[roi], linewidths=1.5)

ax.set_xticks(list(x))
ax.set_xticklabels(LABELS)
ax.set_ylabel("Median r / noise ceiling")
ax.set_title("Encoding accuracy by ResNet-50 layer")
ax.grid(axis="y", color="#DDDDDD", linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(title="ROI", frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "layer_profile.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# == FIGURE 2: VOXEL DISTRIBUTION, ONE ROW PER ROI == #

# each ROI at its best layer from Table 1
best_layer = table.idxmax(axis=1).to_dict()
v = pd.read_csv(ENC / "CSI1_voxels.csv")
v = v[v["nc"] > NC_MIN].copy()
v["r_over_nc"] = v["r"] / v["nc"]

# top row = EarlyVis, bottom row = RSC, following the visual hierarchy
order = ROIS[::-1]
data = [v[(v["ROI"] == roi) & (v["layer"] == best_layer[roi])]["r_over_nc"].to_numpy()
        for roi in order]

fig, ax = plt.subplots(figsize=(7, 3.8))
rng = np.random.default_rng(0)
for i, (roi, vals) in enumerate(zip(order, data)):
    # individual voxels as faint dots, jittered vertically so they don't overlap
    ax.scatter(vals, i + rng.uniform(-0.18, 0.18, len(vals)), s=4,
               color=COLORS[roi], alpha=0.35, linewidths=0)

box = ax.boxplot(data, vert=False, positions=range(len(order)), widths=0.5,
                 showfliers=False, patch_artist=True,
                 medianprops={"color": INK, "linewidth": 1.5},
                 whiskerprops={"color": INK}, capprops={"color": INK},
                 boxprops={"edgecolor": INK, "linewidth": 1})
for patch in box["boxes"]:
    patch.set_facecolor("none")

ax.axvline(1, color=INK, linestyle="--", linewidth=1)
ax.text(1.02, len(order) - 0.45, "noise ceiling", fontsize=8, va="bottom")

# label each row with its best layer, and the share of voxels above 1 on the right
xmax = max(vals.max() for vals in data)
for i, (roi, vals) in enumerate(zip(order, data)):
    pct = 100 * (vals > 1).mean()
    ax.text(xmax * 1.03, i, f"{pct:.0f}% > 1", va="center", fontsize=9)

ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{r} ({best_layer[r].replace('layer', 'L')})" for r in order])
ax.set_xlabel("r / noise ceiling (per voxel)")
ax.set_title("Encoding accuracy across voxels, at each ROI's best layer")
ax.grid(axis="x", color="#DDDDDD", linewidth=0.8)
ax.set_axisbelow(True)
ax.set_xlim(right=xmax * 1.18)
fig.tight_layout()
fig.savefig(FIG / "voxel_distribution.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# == FIGURE 3: PAIRED LAYER DIFFERENCES WITH 95% CIs (TABLE 2) == #

t2 = pd.read_csv(ENC / "CSI1_table2_bootstrap.csv")
t2 = t2[t2["method"] == "image"]          # image-level bootstrap, as reported
comparisons = [("layer4-layer1", "Layer 4 − Layer 1"), ("layer3-layer4", "Layer 3 − Layer 4")]
order = ROIS[::-1]                         # EarlyVis on top, RSC at the bottom

fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
for ax, (comp, title) in zip(axes, comparisons):
    for i, roi in enumerate(order):
        row = t2[(t2["comparison"] == comp) & (t2["ROI"] == roi)].iloc[0]
        tie = row["ci_low"] <= 0 <= row["ci_high"]
        ax.errorbar(row["median"], i,
                    xerr=[[row["median"] - row["ci_low"]], [row["ci_high"] - row["median"]]],
                    fmt="o", markersize=7, capsize=3, color=COLORS[roi],
                    markerfacecolor="white" if tie else COLORS[roi], markeredgewidth=1.5)
    ax.axvline(0, color=INK, linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Difference in r / noise ceiling")
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.8)
    ax.set_axisbelow(True)
axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels(order)
fig.suptitle("Paired layer differences with 95% CIs (open = CI includes 0)", y=1.02, fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "layer_differences.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"Saved figures to {FIG}")
