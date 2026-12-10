
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.ticker import MultipleLocator

# =========================================================
# USER SETTINGS
# =========================================================

EXCEL_FILE = Path(r"C:\Paper-LPBF-3D-Reconstruction\Codes\Thin_wall_drift_tracking\shift_per_layer.xlsx")

SHEET_NAME = "Sheet1"

OUTPUT_DIR = EXCEL_FILE.parent / "Shift_Plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIG_WIDTH = 3
FIG_HEIGHT = 2
FONT_SIZE = 9
DPI = 600

# Exclude layer 1 because its shift is initialized to zero
EXCLUDE_FIRST_LAYER = True

# =========================================================
# PLOT FORMATTING
# =========================================================

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.0,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42
})

# =========================================================
# READ EXCEL DATA
# =========================================================

df = pd.read_excel(
    EXCEL_FILE,
    sheet_name=SHEET_NAME,
    header=1
)

# Read layer numbers
layers = pd.to_numeric(
    df.iloc[:, 0],
    errors="coerce"
)

# Designed wall thicknesses
thickness = np.array([
    0.2, 0.3, 0.4, 0.5, 0.6,
    0.7, 0.8, 0.9, 1.0
])

# Read interlayer shift values
shift_data = df.iloc[:, 1:10].apply(
    pd.to_numeric,
    errors="coerce"
)

# Remove invalid layer rows
valid = layers.notna()

if EXCLUDE_FIRST_LAYER:
    valid = valid & (layers > 1)

shift_data = shift_data.loc[valid]

# =========================================================
# CALCULATE MEAN AND STANDARD DEVIATION
# =========================================================

# Column-wise calculations for each wall thickness
mean_shift = shift_data.mean(axis=0).to_numpy()

std_shift = shift_data.std(
    axis=0,
    ddof=1
).to_numpy()

# Mean absolute shift for additional analysis
mean_absolute_shift = (
    shift_data.abs().mean(axis=0).to_numpy()
)

std_absolute_shift = shift_data.abs().std(axis=0, ddof=1).to_numpy()

# =========================================================
# SAVE STATISTICAL RESULTS
# =========================================================

results = pd.DataFrame({
    "Designed_wall_thickness_mm": thickness,
    "Mean_shift_mm": mean_shift,
    "Standard_deviation_mm": std_shift,
    "Mean_absolute_shift_mm": mean_absolute_shift,
    "Standard_deviation_absolute_shift_mm": std_absolute_shift,
    "Valid_layer_count": shift_data.count().to_numpy()
})

print("\nWall thickness-wise statistics:\n")
print(results.to_string(index=False))

results.to_csv(
    OUTPUT_DIR / "Wall_shift_statistics.csv",
    index=False
)

# =========================================================
# PLOT MEAN SHIFT AND STANDARD DEVIATION
# =========================================================

fig, ax = plt.subplots(
    figsize=(FIG_WIDTH, FIG_HEIGHT),
    dpi=DPI
)

# Mean shift curve
ax.plot(
    thickness,
    mean_absolute_shift,
    color="#1f77b4",
    marker="o",
    markersize=4.5,
    linewidth=1.0,
    label="absolute mean wall shift",
    zorder=3
)

# Standard deviation error bars
ax.errorbar(
    thickness,
    mean_absolute_shift,
    yerr=std_absolute_shift,
    fmt="none",
    ecolor="black",
    elinewidth=1.0,
    capsize=3,
    capthick=1.0,
    label="standard deviation",
    zorder=4
)

# =========================================================
# AXIS FORMATTING
# =========================================================

ax.set_xlabel("designed wall thickness (mm)")
ax.set_ylabel("absolute mean wall shift (mm)")

ax.set_xlim(0.0, 1.2)
ax.set_xticks(np.arange(0.0, 1.21, 0.2))

# Automatic symmetric y-axis limits
max_value = np.nanmax(
    mean_absolute_shift + std_absolute_shift
)

y_limit = max(
    0.02,
    np.ceil(max_value * 1.5 / 0.02) * 0.02
)

#ax.set_ylim(-y_limit, y_limit)
ax.set_ylim(min(0, np.floor(np.nanmin(mean_absolute_shift - std_absolute_shift) / 0.01) * 0.01), max(0.10, np.ceil(max_value * 1.5 / 0.01) * 0.01))
ax.yaxis.set_major_locator(
    MultipleLocator(0.02)
)

# Remove scientific notation
ax.ticklabel_format(
    axis="y",
    style="plain",
    useOffset=False
)

# Grid similar to reference image
ax.grid(
    True,
    color="gray",
    linestyle="-",
    linewidth=0.5,
    alpha=0.25
)

ax.set_axisbelow(True)

ax.tick_params(
    axis="both",
    direction="out",
    length=3,
    width=0.8
)

# Legend
ax.legend(
    loc="upper right",
    frameon=True,
    framealpha=1.0,
    edgecolor="black",
    fancybox=False,
    fontsize=7
)

# =========================================================
# SAVE FIGURE
# =========================================================

fig.tight_layout(pad=0.8)

fig.savefig(
    OUTPUT_DIR / "Mean_absolute_wall_shift_with_SD_vs_thickness.png",
    dpi=DPI
)

fig.savefig(
    OUTPUT_DIR / "Mean_absolute_wall_shift_with_SD_vs_thickness.tiff",
    dpi=DPI
)

# =========================================================
# PLOT 2: MEAN ABSOLUTE WALL SHIFT (WITHOUT STANDARD DEVIATION)
# =========================================================

fig2, ax2 = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)

ax2.plot(thickness, mean_absolute_shift, color="#1f77b4", marker="o",
         markersize=4.5, linewidth=1.0, label="Mean absolute wall shift", zorder=3)
ax2.set_xlabel("designed wall thickness (mm)")
ax2.set_ylabel("mean absolute wall shift (mm)")
ax2.set_xlim(0.0, 1.2)
ax2.set_xticks(np.arange(0.0, 1.21, 0.2))

# Independent nonnegative y-axis for absolute shift
mean_limit = max(0.002, np.ceil(np.nanmax(np.abs(mean_absolute_shift)) * 1.35 / 0.002) * 0.002)
ax2.set_ylim(0, 0.06)
ax2.yaxis.set_major_locator(MultipleLocator(0.01))
ax2.ticklabel_format(axis="y", style="plain", useOffset=False)
ax2.grid(True, color="gray", linestyle="-", linewidth=0.5, alpha=0.25)
ax2.set_axisbelow(True)
ax2.tick_params(axis="both", direction="out", length=3, width=0.8)
ax2.legend(loc="upper right", frameon=True, framealpha=1.0,
           edgecolor="black", fancybox=False, fontsize=7)
fig2.tight_layout(pad=0.8)

for extension in ("png", "tiff"):
    fig2.savefig(OUTPUT_DIR / f"mean_absolute_wall_shift_vs_thickness.{extension}", dpi=DPI)

print("\nResults saved at:")
print(OUTPUT_DIR)

#plt.show()
