
"""
Written by: Erika Sohn

What this code does:
* Checks whether the encoding results depend on the noise-ceiling cutoff
  used to select voxels (main analysis uses NC > 0.1)
* For each cutoff, reports the number of voxels kept, the median r / noise
  ceiling by ROI and layer, the best layer per ROI, and the share of voxels
  scoring above their ceiling (r / NC > 1)

Inputs: results/encoding/resnet50/CSI1_voxels.csv
Outputs: results/encoding/resnet50/CSI1_nc_cutoff_robustness.csv
Run from the repo root: python src/16_nc_cutoff_robustness.py
"""

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
ENC = REPO / "results" / "encoding" / "resnet50"
CUTOFFS = [0.05, 0.1, 0.2, 0.3]

v = pd.read_csv(ENC / "CSI1_voxels.csv")
v["r_over_nc"] = v["r"] / v["nc"]

rows = []
for cut in CUTOFFS:
    # keep only voxels whose noise ceiling passes this cutoff
    kept = v[v["nc"] > cut]
    n_voxels = kept["voxel"].nunique()
    medians = kept.groupby(["ROI", "layer"])["r_over_nc"].median().unstack()
    best = medians.idxmax(axis=1)

    print(f"\n=== NC > {cut}: {n_voxels} voxels ===")
    print(medians.round(3).to_string())
    print("best layer per ROI:", best.to_dict())

    for roi in medians.index:
        for layer in medians.columns:
            in_cell = kept[(kept["ROI"] == roi) & (kept["layer"] == layer)]
            rows.append({
                "cutoff": cut,
                "ROI": roi,
                "layer": layer,
                "voxels": len(in_cell),
                "median_r_over_nc": medians.loc[roi, layer],
                "pct_above_1": 100 * (in_cell["r_over_nc"] > 1).mean(),
                "is_best_layer": best[roi] == layer,
            })

out = pd.DataFrame(rows)
out.to_csv(ENC / "CSI1_nc_cutoff_robustness.csv", index=False)
print(f"\nSaved to {ENC / 'CSI1_nc_cutoff_robustness.csv'}")
