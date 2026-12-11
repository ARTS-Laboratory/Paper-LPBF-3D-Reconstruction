"""LPBF horizontal line-scan pixel values ACROSS the left/right printed-wall edges.

The user's red lines in the schematic are horizontal scans from powder/background
through the wall boundary. This script reads ORIGINAL optical PNG pixels, never
annotated edge-overlays (their RGB values have been overwritten).

Two modes:
  MODE='csv'   : recommended for 40-layer analysis. Uses the measured edge
                 coordinates from measured_3d_STEP_reconstruction/
                 reconstruction_edge_profiles.csv. One cross-edge line per
                 side and image. The line follows the actual edge in each image.
  MODE='manual': for a single image if no edge CSV is available. Click a point
                 on the left boundary, then a point on the right boundary;
                 each point is the center of a horizontal +/-N-pixel scanline.
                 Can instead set MANUAL_LEFT_XY / MANUAL_RIGHT_XY and turn
                 MANUAL_USE_MOUSE=False. Manual mode processes one image only.

The edge CSV stores V2 DESKEWED x coordinates. They are converted back to the
original camera coordinate system and then rotated with the optical image.
Measurements are from nearest-neighbour ROTATED 16-bit PNGs, not overlays.
Nearest-neighbour rotation retains true 12-bit ADC pixel codes (no new gray
levels from interpolation). Rotation still changes sampling-grid orientation.

Install: pip install numpy opencv-python matplotlib
Run:     python lpbf_horizontal_cross_edge_pixel_profiles.py
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import matplotlib.pyplot as plt

# =================== PUBLICATION FIGURE SETTINGS ==========================
# These settings affect only saved presentation figures and annotations.
# Original 12-bit optical measurements and full rotated scientific images
# remain at native pixel resolution to avoid altering the sensor data.
FIGURE_SIZE_IN = (3, 2)             # width x height in inches
FIGURE_DPI = 600                       # saved PNGs: 1200 x 800 pixels
FONT_FAMILY = 'Times New Roman'         # installed on standard Windows systems
FONT_SIZE_PT = 9
AXIS_LABEL_FONT_SIZE_PT = 9
LEGEND_FONT_SIZE_PT = 7
TITLE_FONT_SIZE_PT = 8
TICK_FONT_SIZE_PT = 9

plt.rcParams.update({
    'font.family': FONT_FAMILY,
    'font.size': FONT_SIZE_PT,
    'axes.labelsize': AXIS_LABEL_FONT_SIZE_PT,
    'axes.titlesize': TITLE_FONT_SIZE_PT,
    'xtick.labelsize': TICK_FONT_SIZE_PT,
    'ytick.labelsize': TICK_FONT_SIZE_PT,
    'legend.fontsize': LEGEND_FONT_SIZE_PT,
    'figure.dpi': FIGURE_DPI,
    'savefig.dpi': FIGURE_DPI,
})


def finish_and_save_plot(fig, output_path):
    """Use exactly 3 x 2 inches / 400 dpi; do not use bbox_inches='tight'."""
    # Manual layout is more predictable than tight_layout for a small page.
    fig.subplots_adjust(left=0.19, right=0.97, bottom=0.20, top=0.95)
    fig.savefig(str(output_path), dpi=FIGURE_DPI, facecolor='white')
    plt.close(fig)
# ========================================================================

# ========================= SETTINGS ====================================
# Your project and 0.2-mm specimen folders.
PROJECT_ROOT = Path(r"C:\Paper-LPBF-3D-Reconstruction")
WALL_OUTPUT_DIR = (PROJECT_ROOT / "Codes" / "Thin_wall_drift_tracking"
                   / "Edge_tracking_output_1mm")

# Change IMAGE_DIR only if the original optical_*.png files are elsewhere.
IMAGE_DIR = PROJECT_ROOT / "Test_01" / "processed"
REFERENCE_IMAGE = WALL_OUTPUT_DIR / "reference_1mm.png"
EDGE_CSV = (WALL_OUTPUT_DIR / "LPBF_3D_Reconstruction"
            / "measured_3d_STEP_reconstruction"
            / "reconstruction_edge_profiles.csv")

# All resulting CSVs/plots will be placed in a NEW folder inside
# Edge_tracking_output_1mm, keeping the existing files separate.
#OUTPUT_DIR = WALL_OUTPUT_DIR / "Edge_pixel_profiles"
OUTPUT_DIR = Path(r"C:\Paper-LPBF-3D-Reconstruction\Codes\Thin_wall_drift_tracking\Edge_tracking_output_1mm/Edge_pixel_profiles")


MODE = "csv"             # 'csv' for all 40 images; 'manual' for one image
EXPECTED_LAYERS = 40
HALF_LINE_LENGTH_PX = 20  # 20 pixels outside + edge + 20 pixels inside
LEFT_WALL_FRACTION = 0.68   # position along visible length, top (0) to bottom (1)
RIGHT_WALL_FRACTION = 0.25  # can choose different heights as in the schematic
PLOT_LAYERS = (1, 10, 20, 30, 40)

# Raw PNG intensity is preserved. Bit reduction below is OPTIONAL.
SIMULATE_BIT_DEPTH = True
SOURCE_BITS = 12          # actual ADC bits (not PNG U16 container size)
INPUT_RIGHT_SHIFT = 4     # verified 12-bit LEFT-aligned in U16 PNG
TARGET_BITS = (12, 10, 8, 6, 4)

# Physical rotation of every original optical image, based on the two blue
# reference guides, so the wall's LONG AXIS is vertical before line scans.
# Pixel measurement ALWAYS uses nearest neighbour (not bilinear interpolation).
SAVE_ROTATED_FULL_IMAGES = False   # 40 full U16 rotated images need much disk space
SAVE_ROTATED_SELECTED_CROPS = True # preview of scanlines saved for PLOT_LAYERS
CHECK_LOW_BITS_ZERO = True        # validate left-aligned 12-bit data from the PNGs

# Manual mode settings (use only if you do not have an edge CSV)
MANUAL_IMAGE_INDEX = 1   # 1-based index in sorted optical_*.png filenames
MANUAL_USE_MOUSE = True  # clicking requires an interactive Matplotlib backend
MANUAL_LEFT_XY = (2180, 1200)   # (original x,y), used when MANUAL_USE_MOUSE=False
MANUAL_RIGHT_XY = (2240, 950)

# Difference between inside-wall and outside-background pixel values.
CONTRAST_SAMPLE_MIN_PX = 4
CONTRAST_SAMPLE_MAX_PX = 10
# =======================================================================


def image_files(folder: Path):
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder is missing: {folder}")
    found = []
    for path in folder.iterdir():
        m = re.fullmatch(r"optical_(\d+)\.png", path.name, re.I)
        if m:
            found.append((int(m.group(1)), path))
    if not found:
        raise FileNotFoundError(f"No optical_<number>.png images in {folder}")
    return [p for _, p in sorted(found)]


def read_raw(path: Path) -> np.ndarray:
    # Important: IMREAD_UNCHANGED preserves uint16 pixel levels.
    gray = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if gray is None:
        raise FileNotFoundError(f"Cannot read optical PNG: {path}")
    if gray.ndim != 2:
        raise ValueError(f"Expected single-channel optical PNG, got {gray.shape}: {path}")
    if not np.issubdtype(gray.dtype, np.integer):
        raise ValueError(f"Raw grayscale image must have integer pixel levels; got {gray.dtype}")
    return gray


def reference_slope_mid(path: Path):
    """Replicate reference_geometry's blue-line slope and y_mid for V2 deskew."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Reference image cannot be opened: {path}")
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ys, xs = np.nonzero(cv2.inRange(hsv, (85, 40, 40), (140, 255, 255)))
    if xs.size < 100:
        raise RuntimeError("Two blue reference lines could not be identified")
    order = np.lexsort((xs, ys))
    xs, ys = xs[order], ys[order]
    unique_ys, start, counts = np.unique(ys, return_index=True, return_counts=True)
    row, lefts, rights = [], [], []
    for yy, st, cnt in zip(unique_ys, start, counts):
        if not (2 <= cnt <= 20):
            continue
        xx = xs[st:st + cnt]
        if xx[-1] - xx[0] < 3:
            continue
        row.append(float(yy))
        lefts.append(float(xx[0]))
        rights.append(float(xx[-1]))
    if len(row) < 60:
        raise RuntimeError("Insufficient rows with two blue guide lines")
    row, lefts, rights = map(np.asarray, (row, lefts, rights))
    sep = rights - lefts
    keep = np.abs(sep - np.median(sep)) <= max(4.0, 0.35 * np.median(sep))
    row, lefts, rights = row[keep], lefts[keep], rights[keep]
    if len(row) < 60:
        raise RuntimeError("Blue reference line spacing is inconsistent")
    slope = (np.polyfit(row, lefts, 1)[0] + np.polyfit(row, rights, 1)[0]) / 2
    y_mid = (row.min() + row.max()) / 2
    return float(slope), float(y_mid)


def read_edge_csv(path: Path):
    path = Path(path)  # also accept Windows path strings
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing measured contour coordinates:\n{path}\n"
            "For 40-layer scans, point EDGE_CSV to reconstruction_edge_profiles.csv.\n"
            "For a single-image scan without CSV, set MODE='manual'."
        )
    grouped = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"filename", "sample_y_px", "left_deskewed_px", "right_deskewed_px"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Edge CSV columns must include {sorted(required)}; found {reader.fieldnames}")
        for row in reader:
            try:
                y = float(row["sample_y_px"])
                xl = float(row["left_deskewed_px"])
                xr = float(row["right_deskewed_px"])
            except (KeyError, ValueError, TypeError):
                continue
            if np.isfinite((y, xl, xr)).all() and xl < xr:
                grouped[row["filename"].lower()].append((y, xl, xr))
    for key in grouped:
        grouped[key] = np.array(sorted(grouped[key]), dtype=float)
    return grouped


def rotate_transform(shape, slope):
    """Return expanded-canvas OpenCV rotation M and its inverse.

    V2 reference lines satisfy x_orig = slope * (y_orig - mid) + c.
    OpenCV's rotation convention makes the verticalizing angle
    angle_degrees = -atan(slope) * 180/pi.
    """
    h, w = shape[:2]
    angle = -float(np.degrees(np.arctan(slope)))
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    abs_cos = abs(M[0, 0])
    abs_sin = abs(M[0, 1])
    new_w = int(np.ceil(h * abs_sin + w * abs_cos)) + 2
    new_h = int(np.ceil(h * abs_cos + w * abs_sin)) + 2
    M[0, 2] += new_w / 2.0 - center[0]
    M[1, 2] += new_h / 2.0 - center[1]
    inverse = cv2.invertAffineTransform(M)
    return M, inverse, (new_w, new_h), angle


def transform_point(M, x, y):
    return (float(M[0, 0] * x + M[0, 1] * y + M[0, 2]),
            float(M[1, 0] * x + M[1, 1] * y + M[1, 2]))


def rotate_raw_unchanged_pixels(img, M, size):
    """Actual image rotation. Nearest-neighbor preserves original integer codes."""
    return cv2.warpAffine(img, M, size, flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def edge_points_for_image(rows, slope: float, mid: float, M):
    """Choose left and right scanlines, rotate their V2 DESKEWED edge points."""
    y = rows[:, 0]
    if rows.shape[0] < 2 or y[-1] <= y[0]:
        raise RuntimeError("Not enough valid contour stations")
    points = {}
    for side, fraction, col in (("left", LEFT_WALL_FRACTION, 1),
                                ("right", RIGHT_WALL_FRACTION, 2)):
        original_y = int(round(y[0] + fraction * (y[-1] - y[0])))
        x_deskew = float(np.interp(original_y, y, rows[:, col]))
        original_x = x_deskew + slope * (original_y - mid)
        points[side] = transform_point(M, original_x, original_y)
    return points


def manual_edge_points(img: np.ndarray):
    if not MANUAL_USE_MOUSE:
        return {"left": MANUAL_LEFT_XY, "right": MANUAL_RIGHT_XY}
    # Use an interactive backend (do not set matplotlib.use('Agg')).
    lo, hi = np.percentile(img[::8, ::8], [1, 99])  # sample grid to limit memory
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_title("ZOOM to wall, then click LEFT edge and RIGHT edge (at any desired y)")
    ax.set_xlabel("Original x pixel")
    ax.set_ylabel("Original y pixel")
    fig.tight_layout()
    plt.show(block=False)
    print("Zoom/pan the wall first. Press Enter in the figure when ready to select the points.")
    plt.waitforbuttonpress()
    print("Click once on the LEFT wall edge, then once on the RIGHT wall edge.")
    points = plt.ginput(2, timeout=0, show_clicks=True)
    plt.close(fig)
    if len(points) != 2:
        raise RuntimeError("Two boundary clicks are required")
    return {"left": points[0], "right": points[1]}


def measure_scanline(img, side: str, point, distances):
    """Return raw stored values across boundary (negative=outside, positive=inside)."""
    x_edge, y_edge = point
    yi = int(round(y_edge))
    # Left wall: increasing x goes from outside to inside.
    # Right wall: decreasing x goes from outside to inside.
    direction = 1 if side == "left" else -1
    x = np.rint(float(x_edge) + direction * distances).astype(int)
    if yi < 0 or yi >= img.shape[0] or np.any((x < 0) | (x >= img.shape[1])):
        raise ValueError(f"Horizontal {side} scanline goes outside the image")
    intensity = img[yi, x].astype(np.int64)
    return x, yi, intensity


def contrast_gradient(values, distances):
    inside = (distances >= CONTRAST_SAMPLE_MIN_PX) & (distances <= CONTRAST_SAMPLE_MAX_PX)
    outside = (distances <= -CONTRAST_SAMPLE_MIN_PX) & (distances >= -CONTRAST_SAMPLE_MAX_PX)
    if not np.any(inside) or not np.any(outside):
        return float("nan"), float("nan")
    contrast = float(np.median(values[inside]) - np.median(values[outside]))
    zone = np.abs(distances) <= 4
    grad = float(np.max(np.abs(np.diff(values[zone].astype(float)))))
    return contrast, grad


# def plot_line_profile(d, v, layer, side, name, out, origin=None):
#     """3 x 2 inch, 400 dpi; all Matplotlib lettering uses Times New Roman."""
#     fig, ax = plt.subplots(figsize=FIGURE_SIZE_IN, dpi=FIGURE_DPI)
#     ax.plot(d, v, "o-", markersize=2.5, linewidth=1.0)
#     ax.axvline(0, color="red", ls="--", lw=0.9, label="Detected edge")
#     ax.set_xlabel("distance from edge (pixels)", fontsize=AXIS_LABEL_FONT_SIZE_PT)
#     ax.set_ylabel(f"{SOURCE_BITS}-bit ADC count", fontsize=AXIS_LABEL_FONT_SIZE_PT)
#     ax.set_title(f"Layer {layer:02d} - {side.capitalize()} edge", fontsize=TITLE_FONT_SIZE_PT)
#     ax.tick_params(axis='both', labelsize=TICK_FONT_SIZE_PT)
#     ax.grid(alpha=0.25, linewidth=0.5)
#     ax.legend(fontsize=LEGEND_FONT_SIZE_PT, loc='best', frameon=True)
#     finish_and_save_plot(fig,
#         out / f"layer_{layer:02d}_{side}_horizontal_pixel_profile.png")


def plot_bitdepth(d, adc_values, layer, side, out):
    """Compare quantization levels without changing the source 12-bit ADC data."""
    if not SIMULATE_BIT_DEPTH:
        return
    qmax = (1 << SOURCE_BITS) - 1
    if int(adc_values.max()) > qmax:
        raise ValueError(
            f"Values exceed SOURCE_BITS={SOURCE_BITS} after INPUT_RIGHT_SHIFT={INPUT_RIGHT_SHIFT}. "
            "Check bit alignment; do not rescale each image independently."
        )
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_IN, dpi=FIGURE_DPI)
    for bits in TARGET_BITS:
        if bits > SOURCE_BITS or bits <= 0:
            continue
        drop = SOURCE_BITS - bits
        reduced = (adc_values >> drop) << drop if drop else adc_values.copy()
        ax.step(d, reduced, where="mid", label=f"{bits}-bit", alpha=0.85, linewidth=1.0)
    ax.axvline(0, color="gray", ls="--", lw=0.8)
    ax.set_ylim(2000, 4500)
    ax.set_xlabel("distance from edge (pixels)", fontsize=AXIS_LABEL_FONT_SIZE_PT)
    ax.set_ylabel(f"greyscale intensity ( {SOURCE_BITS}-bit)", fontsize=AXIS_LABEL_FONT_SIZE_PT)
    #ax.set_title(f"Layer {layer:02d} - {side.capitalize()} edge: bit depth",
                 #fontsize=TITLE_FONT_SIZE_PT)
    ax.tick_params(axis='both', labelsize=TICK_FONT_SIZE_PT)
    ax.legend(ncol=3, fontsize=LEGEND_FONT_SIZE_PT, edgecolor="black",
              loc='upper left', frameon=True, columnspacing=0.5,
              handlelength=1.2, handletextpad=0.35, borderpad=0.2)
    ax.grid(alpha=0.25, linewidth=0.5)
    finish_and_save_plot(fig,
        out / f"layer_{layer:02d}_{side}_bitdepth_line_profiles.png")


def overlay_preview(img, points, layer, out, half):
    # Draw on a small local 8-bit ROTATED preview, never on measured raw source.
    xs = [p[0] for p in points.values()]
    ys = [p[1] for p in points.values()]
    x0 = max(0, int(min(xs) - half - 45))
    x1 = min(img.shape[1], int(max(xs) + half + 46))
    y0 = max(0, int(min(ys) - 45))
    y1 = min(img.shape[0], int(max(ys) + 46))
    patch = img[y0:y1, x0:x1]
    lo, hi = np.percentile(patch, [1, 99])
    view = np.clip((patch.astype(np.float32) - float(lo)) * (255.0 / max(float(hi-lo), 1)), 0, 255).astype(np.uint8)
    view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
    labels = []
    for side, (ex, ey) in points.items():
        xx = int(round(ex - x0))
        yy = int(round(ey - y0))
        cv2.line(view, (xx-half, yy), (xx+half, yy), (0, 0, 255), 2)
        cv2.circle(view, (xx, yy), 3, (0, 255, 0), -1)
        labels.append((side, max(0, xx-20), max(12, yy-8)))

    # Display-only scanline preview on an exact 3 x 2 in / 400-dpi canvas.
    # Use Matplotlib text rather than cv2.putText (Hershey, not Times New Roman).
    # The preview is already contrast-stretched 8-bit; original uint16 sensor
    # data and all line-scan calculations remain completely unchanged.
    fig = plt.figure(figsize=FIGURE_SIZE_IN, dpi=FIGURE_DPI, facecolor='white')
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(cv2.cvtColor(view, cv2.COLOR_BGR2RGB),
              interpolation='nearest', aspect='equal')
    for side, xx, yy in labels:
        ax.text(xx, yy, side, color='red', fontsize=7,
                fontfamily=FONT_FAMILY, va='bottom', ha='center')
    ax.set_axis_off()
    fig.savefig(out / f"layer_{layer:02d}_red_scanlines_on_rotated_crop.png",
                dpi=FIGURE_DPI, facecolor='white')
    plt.close(fig)



def main():
    files = image_files(IMAGE_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if len(files) != EXPECTED_LAYERS:
        print(f"Note: found {len(files)} images; expected {EXPECTED_LAYERS}.")

    mode = MODE.lower().strip()
    if mode not in ("csv", "manual"):
        raise ValueError("MODE must be 'csv' or 'manual'")
    groups = read_edge_csv(EDGE_CSV) if mode == "csv" else None
    slope, mid = reference_slope_mid(REFERENCE_IMAGE)
    angle = -float(np.degrees(np.arctan(slope)))
    print(f"Reference slope dx/dy: {slope:+.6f}; rotating by {angle:+.3f} degrees")
    print(f"SOURCE_BITS={SOURCE_BITS}, INPUT_RIGHT_SHIFT={INPUT_RIGHT_SHIFT}")
    print("Sampling ROTATED uint16 images with INTER_NEAREST to retain stored ADC codes")
    if mode == "manual":
        if not (1 <= MANUAL_IMAGE_INDEX <= len(files)):
            raise ValueError("MANUAL_IMAGE_INDEX outside image sequence")
        files_to_run = [(MANUAL_IMAGE_INDEX, files[MANUAL_IMAGE_INDEX-1])]
    else:
        files_to_run = list(enumerate(files, start=1))

    dist = np.arange(-HALF_LINE_LENGTH_PX, HALF_LINE_LENGTH_PX + 1, dtype=int)
    all_samples, metrics = [], []
    stack = {"left": [], "right": []}
    processed = 0
    first_shape = None

    for layer, file in files_to_run:
        if groups is not None and file.name.lower() not in groups:
            print(f"SKIP layer {layer:02d}: no contour rows for {file.name}")
            continue
        raw_img = read_raw(file)
        if first_shape is None:
            first_shape = raw_img.shape
        elif first_shape != raw_img.shape:
            raise ValueError(f"Image dimensions vary: {file.name}: {raw_img.shape} vs {first_shape}")

        if CHECK_LOW_BITS_ZERO and INPUT_RIGHT_SHIFT > 0:
            mask = (1 << INPUT_RIGHT_SHIFT) - 1
            # Sample 2D grid; avoid scanning the entire 20MP image every frame.
            sample_grid = raw_img[::17, ::17]
            nonzero_fraction = float(np.mean((sample_grid & mask) != 0))
            if nonzero_fraction > 1e-4:
                raise ValueError(
                    f"{file.name}: {nonzero_fraction:.2%} sampled PNG values have nonzero lower "
                    f"{INPUT_RIGHT_SHIFT} bits; check the expected Mono12 alignment."
                )

        M, inverse, rotated_size, angle_deg = rotate_transform(raw_img.shape, slope)
        rotated = rotate_raw_unchanged_pixels(raw_img, M, rotated_size)
        if SAVE_ROTATED_FULL_IMAGES and (layer in PLOT_LAYERS or mode == 'manual'):
            rotated_path = OUTPUT_DIR / f"layer_{layer:02d}_rotated_raw16.png"
            if not cv2.imwrite(str(rotated_path), rotated):
                raise OSError(f"Could not save rotated image {rotated_path}")

        if groups is not None:
            points = edge_points_for_image(groups[file.name.lower()], slope, mid, M)
        else:
            # Manual clicks are now made ON THE ROTATED IMAGE.
            points = manual_edge_points(rotated)

        if SAVE_ROTATED_SELECTED_CROPS and (layer in PLOT_LAYERS or mode == "manual"):
            overlay_preview(rotated, points, layer, OUTPUT_DIR, HALF_LINE_LENGTH_PX)

        for side in ("left", "right"):
            x_rot, y_rot, raw_pixels = measure_scanline(rotated, side, points[side], dist)
            adc = raw_pixels >> INPUT_RIGHT_SHIFT
            if int(adc.max()) > (1 << SOURCE_BITS) - 1:
                raise ValueError(
                    f"{file.name}: sampled {int(adc.max())} after >>{INPUT_RIGHT_SHIFT} "
                    f"exceeds {SOURCE_BITS}-bit maximum."
                )
            contrast, gradient = contrast_gradient(adc, dist)
            metrics.append({"layer": layer, "filename": file.name, "side": side,
                            "rotated_scan_y_px": y_rot,
                            "rotated_edge_x_px": round(float(points[side][0]), 3),
                            "rotation_degrees": round(angle_deg, 5),
                            "inside_minus_outside_adc12_counts": round(contrast, 3),
                            "max_edge_step_adc12_counts": round(gradient, 3)})
            for d, xx, raw, aa in zip(dist, x_rot, raw_pixels, adc):
                src_x, src_y = transform_point(inverse, int(xx), y_rot)
                item = {"layer": layer, "filename": file.name, "edge": side,
                        "rotation_degrees": round(angle_deg, 5),
                        "rotated_x_px": int(xx), "rotated_y_px": int(y_rot),
                        "source_x_approx_px": int(round(src_x)),
                        "source_y_approx_px": int(round(src_y)),
                        "relative_distance_px": int(d),
                        "region": "wall" if d > 0 else ("powder" if d < 0 else "edge"),
                        "rotated_original_raw_png_count": int(raw),
                        "adc12_count": int(aa)}
                if SIMULATE_BIT_DEPTH:
                    for bits in TARGET_BITS:
                        if 0 < bits <= SOURCE_BITS:
                            drop = SOURCE_BITS - bits
                            item[f"sim_{bits}bit_on_12bit_scale"] = int((int(aa) >> drop) << drop)
                all_samples.append(item)
            if layer in PLOT_LAYERS or mode == "manual":
                #plot_line_profile(dist, adc, layer, side, file.name, OUTPUT_DIR)
                plot_bitdepth(dist, adc, layer, side, OUTPUT_DIR)
            stack[side].append(adc)
        processed += 1
        del raw_img, rotated
        print(f"Layer {layer:02d}: rotated and sampled both edges: {file.name}")

    if not processed:
        raise RuntimeError("No images processed: check EDGE_CSV names and IMAGE_DIR")
    with (OUTPUT_DIR / "rotated_horizontal_line_pixel_values.csv").open(
        "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_samples[0]))
        writer.writeheader()
        writer.writerows(all_samples)
    with (OUTPUT_DIR / "rotated_cross_edge_contrast_by_layer.csv").open(
        "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    #if mode == "csv":
        #for side in ("left", "right"):
            #plot_heatmap(stack[side], dist, side, OUTPUT_DIR)
        #fig, ax = plt.subplots(figsize=FIGURE_SIZE_IN, dpi=FIGURE_DPI)
        # for side in ("left", "right"):
        #     subset = [r for r in metrics if r["side"] == side]
        #     ax.plot([r["layer"] for r in subset],
        #             [r["inside_minus_outside_adc12_counts"] for r in subset],
        #             "o-", markersize=3, label=f"{side.capitalize()} boundary")
        # ax.axhline(0, color="gray", lw=1)
        # ax.set(xlabel="Sorted optical image index",
        #        ylabel="Inside - outside intensity (12-bit ADC counts)",
        #        title="Rotated wall: cross-edge intensity contrast across layers")
        # ax.legend()
        # ax.grid(alpha=0.25)
        # fig.tight_layout()
        # fig.savefig(OUTPUT_DIR / "rotated_edge_contrast_across_layers.png", dpi=FIGURE_DPI)
        # plt.close(fig)

    (OUTPUT_DIR / "rotation_metadata.txt").write_text(
        f"Reference file: {REFERENCE_IMAGE}\n"
        f"Reference x/y slope: {slope:+.10f}\n"
        f"OpenCV CCW rotation angle: {angle:+.6f} deg\n"
        f"Sampling: cv2.INTER_NEAREST (preserves integer codes)\n"
        f"Image original shape: {first_shape}\n"
        f"Source bits: {SOURCE_BITS}\nInput right shift: {INPUT_RIGHT_SHIFT}\n"
        f"Scanned images: {processed}\n"
        "Coordinates from reconstruction_edge_profiles.csv interpreted as V2 deskewed pixels.\n",
        encoding="utf-8"
    )
    print(f"\nFinished {processed} rotated images. Results: {OUTPUT_DIR}")
    print("Nearest-neighbor rotation preserves input pixel values but changes the spatial sampling grid.")
    print("Validate that the reconstructed edge coordinates correspond to the real wall boundaries.")


if __name__ == "__main__":
    main()
