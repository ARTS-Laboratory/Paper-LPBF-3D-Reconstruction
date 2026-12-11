"""Generate only the mean IoU heatmap from LPBF sensitivity_summary.csv.

Save next to the sensitivity/ folder and run:
    python LPBF_IoU_heatmap.py

Change METRIC to 'std_iou' to plot frame-to-frame IoU standard deviation.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------ USER SETTINGS ------------
ROOT = Path(__file__).resolve().parent
CSV_PATH = Path(r"C:\Paper-LPBF-3D-Reconstruction\Codes\U_net_image_segmentation\sensitivity\sensitivity_summary.csv")
if not CSV_PATH.exists():
    CSV_PATH = ROOT / "sensitivity_summary.csv"  # also works if kept beside the script
OUTPUT_PATH = CSV_PATH.parent / "LPBF_IoU_Heatmap.png"
METRIC = "mean_iou"      # change to "std_iou" if needed
FIG_SIZE = (3.5, 2.5)   # inches
DPI = 600
FONT_FAMILY = "Times New Roman"
FONT_SIZE = 9
CMAP = "viridis"
# ---------------------------------------

if not CSV_PATH.is_file():
    raise FileNotFoundError(f"Cannot find sensitivity summary CSV: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)
required = {"scale", "bit_depth", METRIC}
if not required.issubset(df.columns):
    raise ValueError(f"CSV must contain columns: {sorted(required)}")

# Percentage means percentage of each linear image dimension, not pixel count.
scale_order = [1.0, 0.75, 0.5, 0.25]
bit_order = [4, 6, 8, 10, 12]
heat = df.pivot(index="scale", columns="bit_depth", values=METRIC)
heat = heat.reindex(index=scale_order, columns=bit_order)
if heat.isna().any().any():
    raise ValueError("Some combinations of spatial resolution and bit depth are missing.")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [FONT_FAMILY, "DejaVu Serif"],
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
})
fig, ax = plt.subplots(figsize=FIG_SIZE)
values = heat.to_numpy(dtype=float)
if METRIC == "mean_iou":
    im = ax.imshow(values, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    bar_label = "mean IoU vs. reference"
else:
    im = ax.imshow(values, cmap=CMAP, aspect="auto")
    bar_label = "Standard deviation of IoU"

ax.set_xticks(np.arange(len(bit_order)), labels=[str(b) for b in bit_order])
ax.set_yticks(np.arange(len(scale_order)), labels=[f"{100*s:g}%" for s in scale_order])
ax.set_xlabel("image bit depth")
ax.set_ylabel("linear spatial resolution")

for i in range(len(scale_order)):
    for j in range(len(bit_order)):
        value = values[i, j]
        # Contrast based on the rendered colormap color's luminance.
        rgba = im.cmap(im.norm(value))
        luminance = 0.2126*rgba[0] + 0.7152*rgba[1] + 0.0722*rgba[2]
        ax.text(j, i, f"{value:.4f}", ha="center", va="center",
                fontsize=FONT_SIZE - 1, color="black" if luminance > 0.55 else "white")

colorbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
colorbar.set_label(bar_label, fontsize=FONT_SIZE)
colorbar.ax.tick_params(labelsize=FONT_SIZE - 1)
fig.tight_layout()
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_PATH, dpi=DPI, bbox_inches="tight")
plt.close(fig)
print(f"Heatmap saved: {OUTPUT_PATH}")
