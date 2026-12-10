"""Measured vs. designed LPBF wall thickness, mean +/- sample SD.

Place this script in the same folder as width_per_layer.xlsx, then run:
    python plot_measured_vs_designed_wall_thickness.py

Output: measured_vs_designed_wall_thickness.png (3 x 2 inches, 400 DPI)
        measured_vs_designed_wall_thickness_summary.csv

Requires: numpy, matplotlib. The .xlsx file is read with Python's standard
library (no pandas/openpyxl needed). Times New Roman is used when installed.
"""

from __future__ import annotations

import csv
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

# ========================== USER SETTINGS ===============================
INPUT_XLSX = Path(r"C:\Paper-LPBF-3D-Reconstruction\Codes\Thin_wall_drift_tracking\width_per_layer.xlsx")
OUTPUT_PNG = INPUT_XLSX.parent / "measured_vs_designed_wall_thickness.png"
OUTPUT_CSV = INPUT_XLSX.parent / "measured_vs_designed_wall_thickness_summary.csv"

FIGURE_WIDTH_IN = 3.0
FIGURE_HEIGHT_IN = 2.0
DPI = 600
FONT_FAMILY = "Times New Roman"
FONT_SIZE_PT = 9
LEGEND_SIZE_PT = 7

X_LIMITS = (0.0, 1.2)
Y_LIMITS = (0.0, 1.2)
ERROR_BAR_CAPSIZE_PT = 2.5
# ========================================================================


MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
TAG = "{" + MAIN_NS + "}"


def xlsx_values_first_sheet(filename: Path) -> list[dict[str, object]]:
    """Read numeric/text cell values of the first Excel sheet without Excel libs.

    The spreadsheet used here has no formulas in the measurement columns.
    For formula-driven files, cached Excel formula values must be present.
    """
    if not filename.is_file():
        raise FileNotFoundError(
            f"Cannot find {filename}. Put width_per_layer.xlsx next to this script."
        )

    with zipfile.ZipFile(filename) as zf:
        sheet_name = "xl/worksheets/sheet1.xml"
        if sheet_name not in zf.namelist():
            raise ValueError(f"Cannot locate first worksheet in {filename.name}")

        shared_strings = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ssroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ssroot.findall(TAG + "si"):
                shared_strings.append("".join(t.text or "" for t in si.iter(TAG + "t")))

        root = ET.fromstring(zf.read(sheet_name))
        rows = []
        for xml_row in root.findall(".//" + TAG + "sheetData/" + TAG + "row"):
            cells = {}
            for cell in xml_row.findall(TAG + "c"):
                addr = cell.get("r", "")
                match = re.match(r"[A-Z]+", addr)
                if not match:
                    continue
                col = match.group(0)
                ctype = cell.get("t")
                valnode = cell.find(TAG + "v")
                if ctype == "inlineStr":
                    inode = cell.find(TAG + "is")
                    val = "".join(t.text or "" for t in inode.iter(TAG + "t")) if inode is not None else None
                elif valnode is None or valnode.text is None:
                    val = None
                elif ctype == "s":
                    val = shared_strings[int(valnode.text)]
                elif ctype in ("str", "e"):
                    val = valnode.text
                else:
                    try:
                        val = float(valnode.text)
                    except ValueError:
                        val = valnode.text
                cells[col] = val
            rows.append(cells)
        return rows


def compute_width_statistics(filename: Path):
    rows = xlsx_values_first_sheet(filename)
    # The supplied workbook has a descriptor in row 1, thickness labels in
    # row 2, and one measured-width value per layer in rows 3 onward.
    headers = None
    thickness_column = {}
    for row_idx, row in enumerate(rows):
        matches = {}
        for col, value in row.items():
            match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*mm\s*", str(value), re.I)
            if match:
                matches[col] = float(match.group(1))
        if len(matches) >= 2:
            headers = row_idx
            thickness_column = matches
            break
    if headers is None:
        raise ValueError("Could not find the header row with thickness labels such as '0.2 mm'.")

    result = []
    for col, designed in thickness_column.items():
        measurements = []
        for row in rows[headers + 1:]:
            val = row.get(col)
            if isinstance(val, (int, float)) and np.isfinite(float(val)):
                measurements.append(float(val))
        if len(measurements) < 2:
            raise ValueError(f"Expected at least 2 measured values for designed width {designed:g} mm")
        values = np.asarray(measurements, dtype=float)
        result.append((designed, float(values.mean()), float(values.std(ddof=1)), len(values)))

    result.sort(key=lambda item: item[0])
    return result


def main():
    rows = compute_width_statistics(INPUT_XLSX)
    designed = np.array([row[0] for row in rows])
    mean_width = np.array([row[1] for row in rows])
    std_width = np.array([row[2] for row in rows])

    installed_fonts = {f.name.lower() for f in font_manager.fontManager.ttflist}
    font_to_use = FONT_FAMILY if FONT_FAMILY.lower() in installed_fonts else "Liberation Serif"
    if font_to_use != FONT_FAMILY:
        print(f"WARNING: '{FONT_FAMILY}' is not installed; using '{font_to_use}' instead.")
        print("On Windows, install/enable Times New Roman for the exact requested font.")

    with plt.rc_context({
        "font.family": font_to_use,
        "font.size": FONT_SIZE_PT,
        "axes.labelsize": FONT_SIZE_PT,
        "xtick.labelsize": FONT_SIZE_PT,
        "ytick.labelsize": FONT_SIZE_PT,
        "savefig.dpi": DPI,
    }):
        fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN), dpi=DPI)

        # Ideal agreement reference, not a fitted regression line.
        lo = max(X_LIMITS[0], Y_LIMITS[0])
        hi = min(X_LIMITS[1], Y_LIMITS[1])
        ax.plot([lo, hi], [lo, hi], color="0.48", ls=":", lw=0.9, zorder=1)

        # Plot actual mean widths separately from standard-deviation error bars
        # so the legend shows distinct entries, as in the supplied example.
        ax.plot(designed, mean_width, "o-", color="#1674A5", lw=1.1, ms=4,
                label="measured wall thickness", zorder=4)
        ax.errorbar(designed, mean_width, yerr=std_width,
                    fmt="none", ecolor="black", elinewidth=0.8,
                    capsize=ERROR_BAR_CAPSIZE_PT, capthick=0.8,
                    label="standard deviation", zorder=3)

        ax.set(xlim=X_LIMITS, ylim=Y_LIMITS,
               xlabel="designed wall thickness (mm)",
               ylabel="measured wall thickness (mm)")
        ax.set_xticks(np.arange(0, 1.21, 0.2))
        ax.set_yticks(np.arange(0, 1.21, 0.2))
        ax.grid(True, color="0.82", linewidth=0.5, alpha=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(direction="out", length=3, width=0.8, pad=2)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
        ax.legend(loc="upper left", fontsize=LEGEND_SIZE_PT,
                  frameon=True, facecolor="white", edgecolor="0.25",
                  handlelength=1.6, borderpad=0.35, labelspacing=0.3)

        # Avoid bbox_inches='tight': it changes the requested 3x2-inch size.
        fig.subplots_adjust(left=0.24, right=0.97, bottom=0.26, top=0.97)
        fig.savefig(OUTPUT_PNG, dpi=DPI, facecolor="white")
        plt.close(fig)

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["designed_width_mm", "mean_measured_width_mm",
                         "sample_standard_deviation_mm", "layer_count"])
        for row in rows:
            writer.writerow(row)

    print(f"Graph saved: {OUTPUT_PNG} (3 x 2 in, {DPI} DPI)")
    print(f"Statistics saved: {OUTPUT_CSV}")
    for designed_width, mean, sd, n in rows:
        print(f"  {designed_width:>3.1f} mm: mean={mean:.5f} mm, SD={sd:.5f} mm (n={n})")


if __name__ == "__main__":
    main()
