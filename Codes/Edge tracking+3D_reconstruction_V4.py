"""Integrated reference-guided edge tracking and smooth STEP CAD reconstruction.

Rigid IMAGE ROTATION edition: the blue reference guides determine a single
orthogonal rotation that is applied consistently to all 40 optical frames.
Global tracking and row-wise contour extraction operate in ROTATED coordinates.

Memory-efficient local processing samples ROIs of the mathematically rotated
image with cv2.remap and the INVERSE ROTATION matrix. It does not use a shear.
Use MEMORY_EFFICIENT_PROFILE=False to rotate each complete original frame.

Edge detection uses bilinear-interpolated rigid-rotation pixels; publication
panels alone sample with nearest-neighbor to preserve original uint16 sensor
codes from the 12-bit camera. Measurements and CAD processing are unchanged.
"""
from pathlib import Path
from scipy.ndimage import median_filter, gaussian_filter1d
import cadquery as cq
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont
import struct
import zlib
import re
import csv
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# change the width according to the test case (0.2, 0.4, 0.6, 0.9)
NOMINAL_WIDTH_MM = 1
NOMINAL_LENGTH_MM = 40.0
EXPECTED_LAYER_COUNT = 40
BLUR_KERNEL = 5
PROFILE_SIGMA = 2.0
TRIM_TOP = 15
TRIM_BOTTOM = 15
EDGE_SEARCH_PX = 5   # expand cautiously if large drift, not to next wall
WIDTH_TOLERANCE_PX = 3 # adjust the search window if code is not finding the edges
MAX_CENTER_STEP_PX = 12 # flag, not a physical limit
# Publication panels follow the WALL CROPPING and blue-box layout of the
# user-supplied automatic_thinwall_tracking_v2 example. We use RIGID ROTATION,
# not that example's horizontal shear. Tracking and CAD are unchanged.
# The panel is a uint16 PNG: no grayscale conversion to 8 bits.
PANEL_SIZE = 10
SAVE_BOXED_LAYER_PANELS = True
PANEL_WIDTH_IN = 5.0
PANEL_HEIGHT_IN = 3.0
PANEL_DPI = 600
PANEL_FONT_FAMILY = 'Times New Roman'
PANEL_FONT_SIZE_PT = 8
# Use a Windows Times New Roman file when available; the Windows font is NOT
# copied or distributed with this script.
PANEL_FONT_PATH = None   # optionally r'C:\Windows\Fonts\times.ttf'
# Exactly match the reference script's relative crop dimensions:
#   x = center +/- half(reference_width) +/- 35 px
#   y = reference top/bottom +/- 20 px.
# These are only display crop margins and are the same for all thicknesses.
PANEL_CROP_PADDING_X_PX = 35
PANEL_CROP_PADDING_Y_PX = 20
# The attached reference script uses the same fixed reference-width blue box
# centered on each layer's measured center, NOT a free-fitted rowwise outline.
PANEL_BOX_MODE = 'reference'  # 'reference' (example) or 'detected'
PANEL_BOX_LINE_WIDTH_PX = 2
PANEL_LABEL_TOP_PX = 10
PANEL_TEXT_AREA_HEIGHT_PX = 91
PANEL_BOTTOM_MARGIN_PX = 8
PANEL_COLUMN_SIDE_MARGIN_PX = 8
# The panel sampling uses nearest neighbour: original uint16 sensor pixel
# codes remain unchanged, unlike the INTER_LINEAR used by edge detection.
PANEL_INTERPOLATION = cv2.INTER_NEAREST
PANEL_REQUIRE_UINT16 = True
PANEL_PNG_COMPRESSION = 3

# 16-bit full-height, native-pixel-value edge overlays (independent of panels).
# Nearest-neighbor resampling is used ONLY to assemble overlay backdrops;
# actual edge detection still uses ROTATION_INTERPOLATION = cv2.INTER_LINEAR.
EDGE_OVERLAY_DPI = 600
EDGE_OVERLAY_INTERPOLATION = cv2.INTER_NEAREST
EDGE_OVERLAY_LINE_WIDTH_PX = 3
EDGE_OVERLAY_PNG_COMPRESSION = 3

# Edge-overlay panel pages: 10 overlay images per panel, same physical
# size / DPI / font styling as the boxed drift-style wall panels.
SAVE_EDGE_OVERLAY_PANELS = True
EDGE_OVERLAY_PANEL_SIZE = 10
EDGE_OVERLAY_PANEL_WIDTH_IN = PANEL_WIDTH_IN
EDGE_OVERLAY_PANEL_HEIGHT_IN = PANEL_HEIGHT_IN
EDGE_OVERLAY_PANEL_DPI = PANEL_DPI
EDGE_OVERLAY_PANEL_FONT_SIZE_PT = PANEL_FONT_SIZE_PT
EDGE_OVERLAY_PANEL_TEXT_AREA_HEIGHT_PX = PANEL_TEXT_AREA_HEIGHT_PX
EDGE_OVERLAY_PANEL_LABEL_TOP_PX = PANEL_LABEL_TOP_PX
EDGE_OVERLAY_PANEL_BOTTOM_MARGIN_PX = PANEL_BOTTOM_MARGIN_PX
EDGE_OVERLAY_PANEL_COLUMN_SIDE_MARGIN_PX = PANEL_COLUMN_SIDE_MARGIN_PX
EDGE_OVERLAY_PANEL_PNG_COMPRESSION = EDGE_OVERLAY_PNG_COMPRESSION
EDGE_OVERLAY_PANEL_INTERPOLATION = cv2.INTER_NEAREST

# Rotation sampling and inspection. Keep INTER_LINEAR for geometry, but
# it creates interpolated intensity levels; originals are not overwritten.
ROTATION_INTERPOLATION = cv2.INTER_LINEAR
SAVE_ROTATED_REFERENCE_PREVIEW = True
# Optional full-frame uint16 PNG rotation, disabled for large 5472x3648 data.
# The tracker already samples all required rotated ROIs if this is False.
SAVE_ROTATED_FULL_IMAGES = False

#ROOT = Path(__file__).resolve().parent
ROOT = Path(r"C:\Paper-LPBF-3D-Reconstruction\Test_01\processed")

# change the reference image according to the test case (0.2, 0.4, 0.6, 0.9)
REFERENCE = Path(r"C:\Paper-LPBF-3D-Reconstruction\Codes\Thin_wall_drift_tracking\Edge_tracking_output_1mm\reference_1mm.png") 

# Store RIGID-ROTATION results separately from the existing shear results.
# Change to the appropriate wall-specific folder for other test cases.
OUTPUT = Path(r"C:\Paper-LPBF-3D-Reconstruction\Codes\Thin_wall_drift_tracking\Edge_tracking_output_1mm\LPBF_3D_Reconstruction_RigidRotation") 
OUTPUT.mkdir(parents=True, exist_ok=True)



def discover_layers():
    items = []
    for p in ROOT.iterdir():
        if p.is_file():
            m = re.fullmatch(r'optical_(\d+)\.png', p.name, re.I)
            if m:
                items.append((int(m.group(1)), p))
    items.sort()
    if not items:
        raise FileNotFoundError(f'No optical_<number>.png files in {ROOT}')
    return [p for _, p in items]


def read_image(path):
    original = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if original is None:
        raise FileNotFoundError(path)
    if original.ndim == 2:
        gray = original
        if gray.dtype == np.uint8:
            disp = gray
        else:
            lo, hi = np.percentile(gray, [0.5, 99.5])
            disp = np.clip((gray.astype(np.float32) - lo) * (255.0 / max(hi-lo,1)), 0,255).astype(np.uint8)
        bgr = cv2.cvtColor(disp, cv2.COLOR_GRAY2BGR)
    else:
        bgr = cv2.cvtColor(original, cv2.COLOR_BGRA2BGR) if original.shape[2] == 4 else original
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if gray.dtype != np.uint8:
            lo, hi = np.percentile(gray,[0.5,99.5]); disp = np.clip((gray.astype(np.float32)-lo)*255/max(hi-lo,1),0,255).astype(np.uint8)
            bgr = cv2.cvtColor(disp,cv2.COLOR_GRAY2BGR)
    return gray, bgr


def reference_geometry(bgr):
    """Fit two blue strokes from their LEFTMOST and RIGHTMOST x for each valid y.

    Unlike column projections, works when each guide slopes hundreds of pixels.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (85, 40, 40), (140, 255, 255))
    cv2.imwrite(str(OUTPUT/'reference_blue_mask.png'),blue)
    ys, xs = np.nonzero(blue)
    if len(xs) < 100:
        raise RuntimeError('Insufficient blue pixels. Check reference_blue_mask.png')
    unique_ys, inverse, counts = np.unique(ys, return_inverse=True, return_counts=True)
    # For this reference there are two strokes, each 1-2 px thick per row.
    valid_ys = unique_ys[(counts >= 2) & (counts <= 20)]
    if len(valid_ys) < 60:
        raise RuntimeError('Could not identify enough rows with two blue guides. Inspect reference_blue_mask.png')
    lefts, rights, rows = [], [], []
    for y in valid_ys:
        coords = xs[ys == y]
        if coords.max() - coords.min() < 3:
            continue
        lefts.append(float(coords.min()))
        rights.append(float(coords.max()))
        rows.append(float(y))
    rows = np.asarray(rows); lefts = np.asarray(lefts); rights = np.asarray(rights)
    if len(rows) < 60:
        raise RuntimeError('Reference lacks two distinct blue guides on enough rows.')
    # Robustly remove stray pixels and short badly-detected rows.
    separation = rights - lefts
    median_sep = np.median(separation)
    valid = np.abs(separation-median_sep) <= max(4,0.35*median_sep)
    rows, lefts, rights = rows[valid], lefts[valid], rights[valid]
    if len(rows)<60:
        raise RuntimeError('Inconsistent blue-guide separation. Check reference mask.')
    slope_left, intercept_left = np.polyfit(rows,lefts,1)
    slope_right, intercept_right = np.polyfit(rows,rights,1)
    slope = float((slope_left+slope_right)/2)
    y_mid = float((np.min(rows)+np.max(rows))/2)
    # Inner edges: rightmost blue pixel of left stroke and leftmost of right stroke.
    # Since strokes may be 1-2px, use outer-gap estimate conservatively.
    blue_separation = float(np.median(rights-lefts))
    width_px = blue_separation - 1.0  # approximately one blue stroke pixel
    if width_px <= 2:
        raise RuntimeError(f'Blue guide gap too small ({width_px:.2f} px)')
    ref_center = float(np.median((lefts+rights)/2 - slope*(rows-y_mid)))
    y0 = int(np.min(rows)); y1 = int(np.max(rows))+1
    # ORIGINAL reference coordinates, solely for reference visualization.
    orig_geom = {'slope': slope, 'y_mid': y_mid, 'center': ref_center,
                 'width_px': width_px, 'y0': y0, 'y1': y1}
    preview = bgr.copy()
    for yy in (y0, y1 - 1):
        xx = int(round(ref_center + slope * (yy - y_mid)))
        cv2.circle(preview, (xx, yy), 6, (0, 255, 255), -1)
    plot_slanted_box(preview, ref_center, width_px, y0, y1, orig_geom,
                     'Reference', color=(0, 255, 0))
    cv2.imwrite(str(OUTPUT / 'reference_detected_slanted_guides.png'), preview)

    # ORIGINAL wall direction is (dx/dy, dy/dy) = (slope, 1).
    # OpenCV positive CCW rotation has linear part
    # [cos(theta), sin(theta); -sin(theta), cos(theta)].
    # theta = -atan(slope) makes the transformed guide vertical.
    M, M_inv, (rot_w, rot_h), angle_deg = make_rotation(bgr.shape[:2], slope)
    c_rot, ym_rot = apply_affine(M, ref_center, y_mid)
    # The original horizontal blue-line separation must be projected onto the
    # new transverse axis, which is perpendicular to the original wall.
    w_rot = float(width_px * np.cos(np.deg2rad(angle_deg)))

    # Transform reference centerline ENDPOINTS to set the rotated y interval.
    x0_org = ref_center + slope * (y0 - y_mid)
    x1_org = ref_center + slope * ((y1 - 1) - y_mid)
    _, ya = apply_affine(M, x0_org, y0)
    _, yb = apply_affine(M, x1_org, y1 - 1)
    yr0 = int(np.ceil(min(ya, yb)))
    yr1 = int(np.floor(max(ya, yb))) + 1  # exclusive
    if yr1 - yr0 < 2 * max(TRIM_TOP, TRIM_BOTTOM) + 60:
        raise RuntimeError('Rotated reference interval is too short for tracking.')
    if not (0 <= yr0 < yr1 <= rot_h):
        raise RuntimeError('Rotated reference interval exceeds rotation canvas.')
    if w_rot <= 2:
        raise RuntimeError('Projected reference-guide width is too small.')

    geom = {
        'slope': slope, 'y_mid': y_mid,  # ORIGINAL angle metadata only
        'center': c_rot, 'width_px': w_rot, 'y0': yr0, 'y1': yr1,
        'original_center': ref_center, 'original_width_px': width_px,
        'original_y0': y0, 'original_y1': y1,
        'rotation_deg': angle_deg, 'rotation_M': M,
        'rotation_inv': M_inv, 'rot_shape': (rot_h, rot_w),
    }
    if SAVE_ROTATED_REFERENCE_PREVIEW:
        ref_rotated = rotate_image(bgr, geom)
        for boundary_x in (c_rot - w_rot / 2, c_rot + w_rot / 2):
            xx = int(round(boundary_x))
            cv2.line(ref_rotated, (xx, yr0), (xx, yr1 - 1),
                     (0, 200, 0), 2)
        cv2.imwrite(str(OUTPUT / 'reference_rotated_with_vertical_guides.png'),
                    ref_rotated)
    print(f'Rigid rotation angle: {angle_deg:+.5f} degrees')
    print(f'Reference transverse width: {width_px:.3f} original horizontal px '
          f'-> {w_rot:.3f} rotated perpendicular px')
    print(f'Reference longitudinal span: {y1-y0} original rows '
          f'-> {yr1-yr0} rotated rows')
    return geom


def make_rotation(shape, slope):
    """Rigid, expanded-canvas reference rotation (NO HORIZONTAL SHEAR).

    All frames share the same transform; avoid independently re-estimating
    frame angle or translating individual layers, which could hide true drift.
    """
    h, w = shape[:2]
    angle_deg = -float(np.degrees(np.arctan(float(slope))))
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    abs_cos, abs_sin = abs(M[0, 0]), abs(M[0, 1])
    out_w = int(np.ceil(w * abs_cos + h * abs_sin)) + 2
    out_h = int(np.ceil(w * abs_sin + h * abs_cos)) + 2
    M[0, 2] += out_w / 2.0 - center[0]
    M[1, 2] += out_h / 2.0 - center[1]
    M_inv = cv2.invertAffineTransform(M)
    return M, M_inv, (out_w, out_h), angle_deg


def apply_affine(M, x, y):
    """Map a point in original image pixels to rotated coordinates."""
    return (float(M[0, 0]*x + M[0, 1]*y + M[0, 2]),
            float(M[1, 0]*x + M[1, 1]*y + M[1, 2]))


def rotate_image(img, geom):
    """Physically rotate a full frame about its image center, no cropping.

    Default INTER_LINEAR is suitable for edge tracking; original 12-bit pixel
    codes are NOT preserved in interpolated image pixels.
    """
    h, w = geom['rot_shape']
    return cv2.warpAffine(img, geom['rotation_M'], (w, h),
                          flags=ROTATION_INTERPOLATION,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def rotated_strip(gray, geom, x_start, x_stop, y_start, y_stop,
                  interpolation=None):
    """Sample a RECTANGULAR ROI in the rigidly ROTATED coordinate system.

    Inverse mapping implements the same rigid rotation geometry as
    cv2.warpAffine without allocating a huge full-frame array. Floating-point
    coordinate rounding can cause minor per-pixel interpolation differences.
    Coordinates (xs, ys) describe ROTATED pixels, not original/sheared pixels.
    """
    yy = np.arange(int(y_start), int(y_stop), dtype=np.float32)
    xx = np.arange(int(x_start), int(x_stop), dtype=np.float32)
    if len(yy) < 4 or len(xx) < 5:
        raise RuntimeError('Small rotated ROI; inspect reference geometry.')
    inv = geom['rotation_inv']
    X = xx[None, :]
    Y = yy[:, None]
    map_x = (inv[0, 0] * X + inv[0, 1] * Y + inv[0, 2]).astype(np.float32)
    map_y = (inv[1, 0] * X + inv[1, 1] * Y + inv[1, 2]).astype(np.float32)
    method = ROTATION_INTERPOLATION if interpolation is None else interpolation
    strip = cv2.remap(gray, map_x, map_y, method,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return strip, yy.astype(float), xx.astype(float)


def plot_slanted_box(img, center, width, y0,y1,geom,label,color=(255,0,0)):
    """Draw reference-guide box in ORIGINAL (unrotated) image coordinates."""
    slope=geom['slope']; mid=geom['y_mid']
    corners=[]
    for yy, sign in ((y0,-1),(y0,1),(y1,1),(y1,-1)):
        corners.append([int(round(center+sign*width/2+slope*(yy-mid))),int(yy)])
    cv2.polylines(img,[np.asarray(corners,np.int32)],True,color,2,cv2.LINE_AA)
    xtext=max(5,min(img.shape[1]-200,corners[0][0]))
    cv2.putText(img,label,(xtext,max(25,y0-14)),cv2.FONT_HERSHEY_SIMPLEX,.62,color,2)
    return img


def profile_edges(gray, geom, expected_center):
    corrected=rotate_image(gray,geom)
    blur=cv2.GaussianBlur(corrected,(BLUR_KERNEL,BLUR_KERNEL),0).astype(np.float32)
    y0=geom['y0']+TRIM_TOP; y1=geom['y1']-TRIM_BOTTOM
    if y0>=y1 or y0<0 or y1>blur.shape[0]:
        raise ValueError('Reference y interval is outside layer image. Check camera alignment.')
    # Analyze only near the targeted wall, not the other parallel walls.
    profile=blur[y0:y1,:].mean(axis=0)
    profile=cv2.GaussianBlur(profile[np.newaxis,:],(0,0),sigmaX=PROFILE_SIGMA).ravel()
    grad=np.gradient(profile)
    w=geom['width_px']; n=len(profile)
    left_expect=expected_center-w/2; right_expect=expected_center+w/2
    radius=EDGE_SEARCH_PX
    li=np.arange(max(1,int(left_expect-radius)),min(n-1,int(left_expect+radius+1)))
    ri=np.arange(max(1,int(right_expect-radius)),min(n-1,int(right_expect+radius+1)))
    if not len(li) or not len(ri):
        raise RuntimeError('Search window outside image.')
    # A wall can be brighter OR darker than its background. Try both polarities.
    best=None
    for polarity in (1,-1):
        lg=polarity*grad[li]; rg=-polarity*grad[ri]
        for l in li[np.argsort(lg)[-min(12,len(li)):]]:
            for r in ri[np.argsort(rg)[-min(12,len(ri)):]]:
                width=float(r-l)
                if width<=2 or abs(width-w)>WIDTH_TOLERANCE_PX:
                    continue
                c=(l+r)/2
                strength=float(polarity*(grad[l]-grad[r]))
                score=strength - 0.8*abs(width-w) - 0.65*abs(c-expected_center)
                if best is None or score>best['score']:
                    best={'left':float(l),'right':float(r),'center':float(c),
                          'width_px':width,'score':score, 'polarity':polarity}
    if best is None:
        raise RuntimeError('No suitable wall edges near previous layer; inspect frame and adjust EDGE_SEARCH_PX/WIDTH_TOLERANCE_PX.')
    return best,profile


def make_boxed_panel_item(gray, geom, measurement, layer_number, image_path):
    """Reference-style crop on a RIGIDLY ROTATED uint16 image.

    Mirrors the submitted tracking reference's crop:
       center +/- reference_width/2 +/- 35 pixels, and y +/- 20 pixels.
    The source remains 12-bit sensor values in a uint16 array. An image
    filename and layer number are metadata; text is drawn on the panel only.

    The box can match the submitted example ('reference' width) or display
    globally detected edge separation ('detected'). Both are visualization
    only and cannot change measurements or 3D reconstruction.
    """
    if PANEL_REQUIRE_UINT16 and gray.dtype != np.uint16:
        raise TypeError(
            f"{image_path.name}: expected uint16 PNG containing the camera's "
            f"12-bit readings, received {gray.dtype}."
        )
    center = float(measurement['center'])
    ref_width = float(geom['width_px'])
    y0 = int(geom['y0'])
    y1 = int(geom['y1'])
    if PANEL_BOX_MODE == 'reference':
        box_left = center - ref_width / 2.0
        box_right = center + ref_width / 2.0
    elif PANEL_BOX_MODE == 'detected':
        box_left = float(measurement['left'])
        box_right = float(measurement['right'])
    else:
        raise ValueError("PANEL_BOX_MODE must be 'reference' or 'detected'")

    # Same crop as attached example. Crop is always computed from the
    # reference width, independently of the globally detected edge separation.
    x0 = max(0, int(np.floor(center - ref_width/2.0 - PANEL_CROP_PADDING_X_PX)))
    x1 = min(int(geom['rot_shape'][1]),
             int(np.ceil(center + ref_width/2.0 + PANEL_CROP_PADDING_X_PX + 1)))
    ya = max(0, int(y0 - PANEL_CROP_PADDING_Y_PX))
    yb = min(int(geom['rot_shape'][0]), int(y1 + PANEL_CROP_PADDING_Y_PX + 1))
    strip, _, xs = rotated_strip(
        gray, geom, x0, x1, ya, yb, interpolation=PANEL_INTERPOLATION
    )
    if strip.dtype != np.uint16:
        raise TypeError(f'Panel crop must be uint16, received {strip.dtype}')
    return {
        'layer': int(layer_number),
        'name': image_path.stem,
        'image16': strip.copy(),
        'left_local': box_left - float(xs[0]),
        'right_local': box_right - float(xs[0]),
        'box_top_local': y0 - float(ya),
        'box_bottom_local': y1 - float(ya),
    }


def load_panel_font():
    """Find Times New Roman and render at EXACTLY 9 pt / chosen print DPI.

    Works on standard Windows Python installations. When Times New Roman is
    unavailable (e.g. Linux), a compatible serif fallback is used with warning.
    """
    font_size_px = int(round(PANEL_FONT_SIZE_PT * PANEL_DPI / 72.0))
    candidates = []
    if PANEL_FONT_PATH:
        candidates.append(Path(PANEL_FONT_PATH))
    candidates.extend([
        Path(r'C:\Windows\Fonts\times.ttf'),
        Path(r'C:\Windows\Fonts\Times New Roman.ttf'),
        Path('/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'),
    ])
    # Pillow usually locates installed TrueType fonts directly by filename.
    for name in ('times.ttf', 'Times New Roman.ttf'):
        try:
            return ImageFont.truetype(name, font_size_px)
        except (OSError, ValueError):
            pass
    for candidate in candidates:
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), font_size_px)
            except (OSError, ValueError):
                pass

    # Fallback is needed only on machines without Times New Roman.
    for fallback in (
        '/usr/share/fonts/truetype/tinos/Tinos-Regular.ttf',
        '/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',
    ):
        p = Path(fallback)
        if p.is_file():
            print('WARNING: Times New Roman not installed; using a serif '
                  f'fallback only for the panel labels: {p.name}')
            return ImageFont.truetype(str(p), font_size_px)

    raise FileNotFoundError(
        'Times New Roman font could not be loaded. Set PANEL_FONT_PATH to the '
        'installed times.ttf on your Windows machine.'
    )


def add_png_dpi_metadata(path, dpi):
    """Insert 600-DPI pHYs chunk without changing the OpenCV 16-bit PNG pixels.

    PNG specifies physical resolution in integer pixels per metre.
    """
    png = Path(path)
    contents = png.read_bytes()
    signature = b'\x89PNG\r\n\x1a\n'
    if not contents.startswith(signature):
        raise ValueError(f'Not a PNG: {png}')
    ppm = int(round(float(dpi) / 0.0254))
    physical_data = struct.pack('>IIB', ppm, ppm, 1)
    physical_chunk = (struct.pack('>I', len(physical_data))
                      + b'pHYs' + physical_data
                      + struct.pack('>I', zlib.crc32(b'pHYs' + physical_data)
                                    & 0xffffffff))

    # Insert immediately following IHDR; all image data chunks remain unchanged.
    ihdr_end = 8 + 4 + 4 + struct.unpack('>I', contents[8:12])[0] + 4
    if contents[12:16] != b'IHDR':
        raise ValueError('PNG has no valid IHDR.')
    png.write_bytes(contents[:ihdr_end] + physical_chunk
                    + contents[ihdr_end:])


def save_boxed_layer_panel(items, path):
    """Save ten walls on a TRUE 16-bit PNG, exactly 5 x 2 in at 600 DPI.

    Important:
    1. Wall height is maximized within the printable figure.
    2. Each wall is resized with ONE common x/y scaling factor.
    3. No aspect-ratio stretching or grayscale conversion to uint8 occurs.
    4. Source 12-bit codes (in uint16) remain unchanged in sampled wall pixels.
    5. Blue outlines and labels are annotations, NOT raw sensor pixels.
    6. The cropping and fixed-width guide box match the attached tracking
       script, adjusted only for true rigid rotation and 10 panels/figure.
    """
    if not items:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    width_px = int(round(PANEL_WIDTH_IN * PANEL_DPI))
    height_px = int(round(PANEL_HEIGHT_IN * PANEL_DPI))
    slots = max(1, int(PANEL_SIZE))
    column_width_px = width_px / slots
    wall_y0 = int(PANEL_TEXT_AREA_HEIGHT_PX)
    wall_y1 = height_px - int(PANEL_BOTTOM_MARGIN_PX)
    target_wall_height = wall_y1 - wall_y0
    if target_wall_height < 10:
        raise ValueError('Publication panel height is too small.')

    # White BGR canvas saved as RGB-compatible 16-bit PNG.
    panel = np.full((height_px, width_px, 3), 65535, dtype=np.uint16)

    for j, item in enumerate(items):
        raw = item['image16']
        if raw.dtype != np.uint16 or raw.ndim != 2:
            raise TypeError('Each publication wall crop must be grayscale uint16.')
        source_h, source_w = raw.shape
        center_x = int(round((j + 0.5) * column_width_px))
        column_margin = int(PANEL_COLUMN_SIDE_MARGIN_PX)
        max_width = max(1, int(np.floor(column_width_px)) - 2 * column_margin)

        # ONE uniform scale factor for the x and y directions. If a crop is
        # wider than its column, shrink both dimensions by the same factor.
        scale = min(target_wall_height / source_h, max_width / source_w)
        output_h = max(1, int(round(source_h * scale)))
        output_w = max(1, int(round(source_w * scale)))
        resized = cv2.resize(
            raw, (output_w, output_h),
            interpolation=PANEL_INTERPOLATION
        )
        # Nearest-neighbor resampling retains sampled source pixel codes.
        assert resized.dtype == np.uint16

        left_panel = center_x - output_w // 2
        top_panel = wall_y0 + (target_wall_height - output_h) // 2
        right_panel = left_panel + output_w
        bottom_panel = top_panel + output_h
        if not (0 <= left_panel < right_panel <= width_px and
                0 <= top_panel < bottom_panel <= height_px):
            raise RuntimeError('One of the wall crops would fall outside the panel.')

        panel[top_panel:bottom_panel, left_panel:right_panel] = (
            cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        )

        # Draw the attached example's fixed-width blue guide box, or the
        # optional detected-edge box. Top/bottom are OFFSET by the same 20 px
        # margin that the original script uses (not drawn at image edges).
        lx = left_panel + int(round(item['left_local'] * scale))
        rx = left_panel + int(round(item['right_local'] * scale))
        lx = int(np.clip(lx, left_panel, right_panel - 1))
        rx = int(np.clip(rx, left_panel, right_panel - 1))
        if rx < lx:
            raise RuntimeError('Panel detected right edge is left of the left edge.')
        ty = top_panel + int(round(item['box_top_local'] * scale))
        by = top_panel + int(round(item['box_bottom_local'] * scale))
        ty = int(np.clip(ty, top_panel, bottom_panel - 1))
        by = int(np.clip(by, top_panel, bottom_panel - 1))
        cv2.rectangle(
            panel, (lx, ty), (rx, by),
            (65535, 0, 0), int(PANEL_BOX_LINE_WIDTH_PX),
            lineType=cv2.LINE_8
        )

    # Render 9-pt Times New Roman to an annotation-only grayscale mask.
    # With 10 columns in 5 inches, "Layer 10" may exceed one column if a
    # fallback serif font is used. Narrow the LABEL MASK uniformly across
    # columns only when necessary; wall images are NEVER stretched.
    font = load_panel_font()
    mask = Image.new('L', (width_px, height_px), 0)
    texts = [f"Layer {item['layer']}" for item in items]
    original_text_width = int(np.ceil(max(font.getlength(t) for t in texts))) + 12
    label_width = min(original_text_width, max(1, int(column_width_px) - 12))
    for j, label in enumerate(texts):
        center_x = int(round((j + 0.5) * column_width_px))
        label_mask = Image.new('L', (original_text_width,
                                     int(PANEL_TEXT_AREA_HEIGHT_PX)), 0)
        ImageDraw.Draw(label_mask).text(
            (original_text_width // 2, int(PANEL_LABEL_TOP_PX)), label,
            fill=255, font=font, anchor='mt'
        )
        if label_width < original_text_width:
            label_mask = label_mask.resize(
                (label_width, label_mask.height), Image.Resampling.LANCZOS
            )
        mask.paste(label_mask, (center_x - label_mask.width // 2, 0))

    mask_array = np.asarray(mask, dtype=np.uint16)
    for channel in range(3):
        # Local pixel-wise 16-bit compositing. Text is black on white.
        panel[:, :, channel] = (
            (panel[:, :, channel].astype(np.uint32)
             * (255 - mask_array.astype(np.uint32)) + 127) // 255
        ).astype(np.uint16)

    if not cv2.imwrite(str(path), panel,
                       [cv2.IMWRITE_PNG_COMPRESSION, PANEL_PNG_COMPRESSION]):
        raise OSError(f'Unable to write 16-bit publication panel: {path}')
    add_png_dpi_metadata(path, PANEL_DPI)

    # Verify that OpenCV decodes the panel as 16-bit, never uint8.
    check = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if check is None or check.dtype != np.uint16 or check.shape != panel.shape:
        raise RuntimeError(
            f'Saved panel did not retain 16-bit color depth: {path}'
        )
    print(f'Saved reference-style 16-bit panel: {path.name} '
          f'({width_px}x{height_px} px, {PANEL_DPI} DPI, '
          f'{len(items)} aspect-preserved walls; box={PANEL_BOX_MODE})')



def chart(x,y,name,ylabel,reference=None):
    fig,ax=plt.subplots(figsize=(8,4.5));ax.plot(x,y,'o-',lw=1.4,ms=3)
    if reference is not None:ax.axhline(reference,color='gray',ls='--')
    ax.set(xlabel='Layer number (numerically sorted optical filenames)',ylabel=ylabel)
    ax.grid(alpha=.3);fig.tight_layout();fig.savefig(OUTPUT/name,dpi=250);plt.close(fig)



def save_mean_shift_summary(rows, total_frames, shift_key, definition):
    """Summarize shifts, excluding the first frame's artificial zero baseline.

    Includes all finite shifts and separately the automatically accepted ('OK')
    shifts, so suspicious results cannot silently influence the validated mean.
    """
    transition_count = max(total_frames - 1, 0)
    data = []
    accepted = []
    for row in rows:
        if row.get('layer', 0) <= 1:
            continue
        value = row.get(shift_key, float('nan'))
        try:
            value = float(value)
        except (ValueError, TypeError):
            continue
        if not np.isfinite(value):
            continue
        data.append(value)
        if row.get('status') == 'OK':
            accepted.append(value)

    def stats(values):
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            return float('nan'), float('nan')
        return float(np.mean(values)), float(np.mean(np.abs(values)))

    raw_signed, raw_absolute = stats(data)
    accepted_signed, accepted_absolute = stats(accepted)

    text_lines = [
        'Mean wall shift across the image sequence',
        f'Shift definition: {definition}',
        f'Images processed: {total_frames}',
        f'Possible consecutive transitions: {transition_count}',
        'First image excluded: it has no preceding image (zero is only a plotting baseline).',
        f'Finite shift measurements: {len(data)}',
        f'Automatically accepted (status OK): {len(accepted)}',
        f'Mean signed shift (mm): {raw_signed:+.8f}',
        f'Mean absolute shift (mm): {raw_absolute:.8f}',
        #f'Mean signed shift, accepted only (mm): {accepted_signed:+.8f}',
        #f'Mean absolute shift, accepted only (mm): {accepted_absolute:.8f}',
        'Signed means can cancel positive and negative shifts.',
        'Absolute means measure average shift magnitude, regardless of direction.',
        'Review status is an automatic flag, not independent physical validation.',
    ]
    (OUTPUT / 'mean_shift_summary.txt').write_text('\n'.join(text_lines) + '\n', encoding='utf-8')

    records = [
        ('all_finite', len(data), raw_signed, raw_absolute),
        ('automatically_accepted', len(accepted), accepted_signed, accepted_absolute),
    ]
    with (OUTPUT / 'mean_shift_summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['category', 'number_of_shifts', 'possible_shifts',
                         'mean_signed_shift_mm', 'mean_absolute_shift_mm', 'definition'])
        for label, count, mean_signed, mean_abs in records:
            writer.writerow([label, count, transition_count, mean_signed, mean_abs, definition])

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    x = np.arange(2)
    width = 0.35
    a = [raw_signed, accepted_signed]
    b = [raw_absolute, accepted_absolute]
    ax.bar(x - width/2, a, width, label='Mean signed shift')
    ax.bar(x + width/2, b, width, label='Mean absolute shift')
    ax.axhline(0, color='gray', lw=0.9)
    ax.set_xticks(x, [f'All finite\n(n={len(data)})',
                      f'Automatically accepted\n(n={len(accepted)})'])
    ax.set_ylabel('Average shift (mm)')
    ax.set_title(f'Mean wall shift across {total_frames} frames\n{definition}')
    ax.legend()
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    #fig.savefig(OUTPUT / 'mean_shift_summary.png', dpi=250)
    plt.close(fig)

    print(f'\nMean-shift summary ({definition}; {total_frames} frames):')
    print(f'  All finite: n={len(data)}/{transition_count}; '
          f'signed={raw_signed:+.6f} mm; absolute={raw_absolute:.6f} mm')
    print(f'  Automatically accepted: n={len(accepted)}/{transition_count}; '
          f'signed={accepted_signed:+.6f} mm; absolute={accepted_absolute:.6f} mm')
    return text_lines



# ====================== RECONSTRUCTION SETTINGS =============================
# No external tracking CSV required: global tracking runs in the same script.
LAYER_THICKNESS_MM = 0.030
# Optional independently verified physical pixel pitches. If None, the nominal
# reference width and blue-guide length determine scale (not metrology).
PIXEL_SIZE_X_MM = None
PIXEL_SIZE_Y_MM = None

# False runs full-frame GLOBAL profile_edges on a rigidly rotated image.
# True retains the same gradient candidates/penalties/previous-layer prior,
# but computes the mean profile from an inverse-rotated narrow strip to save RAM.
MEMORY_EFFICIENT_PROFILE = True

# 'rowwise' reconstructs both measured contours along the visible wall length.
# 'layer_average' extrudes the single global edge pair along that length.
RECONSTRUCTION_MODE = 'rowwise'
ROW_SAMPLE_STEP_PX = 4
ROW_EDGE_SEARCH_PX = 12
ROW_MEDIAN_WINDOW_PX = 15
ROW_SMOOTH_SIGMA_PX = 3.0
MIN_ROW_VALID_FRACTION = 0.30
ROW_MIN_WIDTH_FACTOR = 0.45
ROW_MAX_WIDTH_FACTOR = 1.60

# If local contours cannot be verified, use the global layer-average pair and FLAG
# the layer explicitly. Set False to stop instead of using a coarse fallback.
ALLOW_FLAGGED_ROW_FALLBACK = True
# Refuse to export an invalid 3D shape if global tracking entirely failed.
STOP_IF_TRACKING_FAILED = True
SAVE_EDGE_OVERLAYS = True
# CAD smoothing changes local sub-layer edge roughness. The mean left and
# right edge of every measured layer is re-anchored to the global pair.
CAD_LENGTH_STATIONS = 65             # spline interpolation points along 40 mm
CAD_LENGTH_SMOOTH_SIGMA_MM = 0.15     # 0 turns off longitudinal smoothing
CAD_BUILD_SMOOTH_SIGMA_LAYERS = 0.55  # 0 turns off interlayer smoothing
CAD_MIN_WIDTH_MM = 0.003             # positive-thickness sanity check
CAD_SAVE_PREVIEW = False             # optional PNG; STEP itself is never triangulated
CAD_PREVIEW_TESSELLATION_MM = 0.12    # display tessellation only, never exported as STL
RECON_DIR = OUTPUT / 'measured_3d_STEP_reconstruction'
# ============================================================================


def read_gray_unchanged(path):
    """Avoid creating full-frame 8-bit BGR copies for 16-bit optical images."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f'Cannot read image: {path}')
    if im.ndim == 3:
        if im.shape[2] == 4:
            return cv2.cvtColor(im, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return im


def profile_edges_low_memory(gray,geom,expected_center):
    """Global gradient algorithm evaluated in narrow RIGIDLY ROTATED field.

    Same: 5x5 blur, length-average profile, sigma=PROFILE_SIGMA,
    left/right gradient candidates, 0.8 width and 0.65 center penalties.
    """
    w=float(geom['width_px'])
    radius=EDGE_SEARCH_PX
    padding=max(20,int(4*PROFILE_SIGMA)+8)
    x0=int(np.floor(expected_center-w/2-radius-padding))
    x1=int(np.ceil(expected_center+w/2+radius+padding))+1
    y0=int(geom['y0']+TRIM_TOP)
    y1=int(geom['y1']-TRIM_BOTTOM)
    if y0>=y1 or y0<0 or y1>geom['rot_shape'][0]:
        raise ValueError('Invalid reference y interval relative to optical image.')
    # Include two extra rows to keep 5x5 Gaussian treatment identical to
    # the full-frame implementation in the measured region.
    strip,_,xx=rotated_strip(gray,geom,x0,x1,y0-2,y1+2)
    blurred=cv2.GaussianBlur(strip,(BLUR_KERNEL,BLUR_KERNEL),0)
    profile=blurred[2:-2].astype(np.float32).mean(axis=0)
    profile=cv2.GaussianBlur(profile[np.newaxis,:],(0,0),sigmaX=PROFILE_SIGMA).ravel()
    grad=np.gradient(profile)
    le=expected_center-w/2
    re=expected_center+w/2
    li=np.arange(max(1,int(le-radius)),min(geom['rot_shape'][1]-1,int(le+radius+1)))
    ri=np.arange(max(1,int(re-radius)),min(geom['rot_shape'][1]-1,int(re+radius+1)))
    li=li[(li>=x0+2)&(li<x1-2)]
    ri=ri[(ri>=x0+2)&(ri<x1-2)]
    if not len(li) or not len(ri):
        raise RuntimeError('Global edge windows outside local rotated strip.')
    best=None
    for polarity in (1,-1):
        lg=polarity*grad[li-x0]
        rg=-polarity*grad[ri-x0]
        for l in li[np.argsort(lg)[-min(12,len(li)):]]:
            for r in ri[np.argsort(rg)[-min(12,len(ri)):]]:
                width=float(r-l)
                if width<=2 or abs(width-w)>WIDTH_TOLERANCE_PX:
                    continue
                c=(l+r)/2.0
                strength=float(polarity*(grad[l-x0]-grad[r-x0]))
                score=strength-0.8*abs(width-w)-0.65*abs(c-expected_center)
                if best is None or score>best['score']:
                    best={'left':float(l),'right':float(r),'center':float(c),
                          'width_px':width,'score':score,'polarity':polarity}
    if best is None:
        raise RuntimeError('No global edge pair near previous layer; inspect image.')
    return best,profile


def rowwise_contours(gray,geom,measurement,sample_ys):
    """Refine contours in ROTATED axes; preserve global mean edge pair.

    Candidate neighborhoods come from globally measured left/right, never from
    an independently re-estimated center or a forced nominal thickness.
    """
    left0=float(measurement['left']);right0=float(measurement['right'])
    y0=int(geom['y0']);y1=int(geom['y1'])
    radius=max(ROW_EDGE_SEARCH_PX,int(round(0.20*(right0-left0))))
    padding=radius+20
    x0=int(np.floor(left0-padding));x1=int(np.ceil(right0+padding))+1
    strip,ys,xs=rotated_strip(gray,geom,x0,x1,y0,y1)
    smooth=cv2.GaussianBlur(strip,(5,9),0).astype(np.float32)
    gradient=np.gradient(smooth,axis=1)
    polarity=int(measurement['polarity'])
    li=np.flatnonzero(np.abs(xs-left0)<=radius)
    ri=np.flatnonzero(np.abs(xs-right0)<=radius)
    if len(li)<3 or len(ri)<3:
        raise RuntimeError('Insufficient row-wise candidate pixels.')
    # Follow the same edge-gradient polarity as global tracking; do not re-estimate it.
    # Low-confidence rows will be interpolated from detected neighbors.
    strength_scale=max(1e-5,float(np.percentile(np.abs(gradient),95)))
    penalty_left=0.25*strength_scale*(np.abs(xs[li]-left0)/radius)
    penalty_right=0.25*strength_scale*(np.abs(xs[ri]-right0)/radius)
    ls=polarity*gradient[:,li]-penalty_left[None,:]
    rs=-polarity*gradient[:,ri]-penalty_right[None,:]
    il=li[np.argmax(ls,axis=1)]
    ir=ri[np.argmax(rs,axis=1)]
    left=xs[il].copy();right=xs[ir].copy()
    width=right-left
    coarse_width=right0-left0
    row_strength=np.minimum(polarity*gradient[np.arange(len(ys)),il],
                            -polarity*gradient[np.arange(len(ys)),ir])
    valid=(row_strength>0.02*strength_scale)&(width>ROW_MIN_WIDTH_FACTOR*coarse_width)&(width<ROW_MAX_WIDTH_FACTOR*coarse_width)
    valid_fraction=float(valid.mean())
    if valid_fraction < MIN_ROW_VALID_FRACTION or np.count_nonzero(valid)<5:
        raise RuntimeError(f'Insufficient credible rowwise edge detections: {valid_fraction:.1%}.')
    left=np.interp(ys,ys[valid],left[valid]);right=np.interp(ys,ys[valid],right[valid])
    window=ROW_MEDIAN_WINDOW_PX|1
    left=gaussian_filter1d(median_filter(left,size=window),ROW_SMOOTH_SIGMA_PX)
    right=gaussian_filter1d(median_filter(right,size=window),ROW_SMOOTH_SIGMA_PX)
    l=np.interp(sample_ys,ys,left);r=np.interp(sample_ys,ys,right)
    # Mean-anchoring constraint: if the global detector reports L_i, R_i,
    # row-wise refined edges average exactly to those same global edges.
    l+=left0-float(l.mean())
    r+=right0-float(r.mean())
    if np.any(r-l<=0.2):
        raise RuntimeError('Row-wise contours crossed after global mean anchoring.')
    diagnostics={'valid_row_fraction':valid_fraction,
                 'mean_width_px':float(np.mean(r-l)),
                 'std_width_px':float(np.std(r-l)),
                 'rowwise_status':'ROW_REFINED'}
    return l,r,diagnostics,strip,xs


def save_contour_overlay(strip, sample_ys, left, right, xs, geom, center, path):
    """Save a full-resolution, 16-bit BGR PNG edge overlay without downsampling.

    Grayscale pixels stay uint16 with their sampled camera intensity codes;
    there is NO percentile contrast stretch, 8-bit conversion or image resize.
    With EDGE_OVERLAY_INTERPOLATION=INTER_NEAREST in main(), each displayed
    grayscale pixel is copied from a nearby original optical sensor pixel.
    Red = left detected contour; blue = right detected contour; green =
    globally tracked center. Only the lines overwrite camera intensity values.

    DPI is print metadata, not spatial sampling: the original rotated ROI
    array dimensions are saved without alteration.
    """
    if strip.ndim != 2 or strip.dtype != np.uint16:
        raise TypeError(
            'Full-height edge overlays require grayscale uint16 input '
            f'(received shape={strip.shape}, dtype={strip.dtype}).'
        )
    if strip.shape[1] != len(xs):
        raise ValueError('Overlay x-coordinate samples do not match strip width.')

    # OpenCV preserves 16-bit precision when converting GRAY16 -> BGR16.
    overlay16 = cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR)
    h, w = strip.shape
    origin_x = float(xs[0])
    origin_y = float(geom['y0'])

    # Draw connected contours at their FULL vertical pixel coordinates.
    # The detection samples may be 4 rows apart; connecting them is a
    # DISPLAY operation only. No contour coordinates or CAD values change.
    def draw_edge_curve(edge_x, color_bgr16):
        points = []
        for y, x in zip(sample_ys, edge_x):
            yy = int(round(float(y) - origin_y))
            xx = int(round(float(x) - origin_x))
            if 0 <= yy < h and 0 <= xx < w:
                points.append((xx, yy))
        if len(points) >= 2:
            cv2.polylines(
                overlay16, [np.asarray(points, dtype=np.int32)],
                isClosed=False, color=color_bgr16,
                thickness=EDGE_OVERLAY_LINE_WIDTH_PX, lineType=cv2.LINE_8
            )
        elif len(points) == 1:
            cv2.circle(overlay16, points[0],0,color_bgr16, -1)

    draw_edge_curve(left,  (0, 0, 65535))     # red, left boundary
    draw_edge_curve(right, (65535, 0, 0))     # blue, right boundary

    center_x = int(round(float(center) - origin_x))
    if 0 <= center_x < w:
        cv2.line(
            overlay16, (center_x, 0), (center_x, h - 1),
            (0, 65535, 0), EDGE_OVERLAY_LINE_WIDTH_PX, lineType=cv2.LINE_8
        )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() != '.png':
        path = path.with_suffix('.png')
    if not cv2.imwrite(
        str(path), overlay16,
        [cv2.IMWRITE_PNG_COMPRESSION, EDGE_OVERLAY_PNG_COMPRESSION]
    ):
        raise OSError(f'Unable to save the 16-bit PNG overlay: {path}')
    if EDGE_OVERLAY_DPI is not None:
        add_png_dpi_metadata(path, EDGE_OVERLAY_DPI)

    # Ensure that writing the annotated PNG never silently falls back to 8-bit.
    verification = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if (verification is None or verification.dtype != np.uint16
            or verification.shape != (h, w, 3)):
        raise RuntimeError(f'Saved overlay is not native-size 16-bit BGR: {path}')



def save_edge_overlay_panel(items, path):
    """Save a 16-bit PNG panel containing 10 edge-overlay images.

    This is only a visualization panel. It does not affect: edge detection,
    drift tracking, row-wise contours, or 3D reconstruction. The panel uses
    the same physical size, DPI and font styling as the boxed wall panels.
    """
    if not items:
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    width_px = int(round(EDGE_OVERLAY_PANEL_WIDTH_IN * EDGE_OVERLAY_PANEL_DPI))
    height_px = int(round(EDGE_OVERLAY_PANEL_HEIGHT_IN * EDGE_OVERLAY_PANEL_DPI))
    slots = max(1, int(EDGE_OVERLAY_PANEL_SIZE))
    column_width_px = width_px / slots

    wall_y0 = int(EDGE_OVERLAY_PANEL_TEXT_AREA_HEIGHT_PX)
    wall_y1 = height_px - int(EDGE_OVERLAY_PANEL_BOTTOM_MARGIN_PX)
    target_wall_height = wall_y1 - wall_y0
    if target_wall_height < 10:
        raise ValueError('Edge-overlay panel height is too small.')

    panel = np.full((height_px, width_px, 3), 65535, dtype=np.uint16)

    for j, item in enumerate(items):
        overlay = cv2.imread(str(item['path']), cv2.IMREAD_UNCHANGED)
        if overlay is None:
            raise FileNotFoundError(f"Could not read overlay image: {item['path']}")
        if overlay.dtype != np.uint16 or overlay.ndim != 3 or overlay.shape[2] != 3:
            raise TypeError(
                f"Overlay image must be 16-bit BGR PNG. Got shape={overlay.shape}, dtype={overlay.dtype}"
            )

        source_h, source_w = overlay.shape[:2]
        center_x = int(round((j + 0.5) * column_width_px))
        column_margin = int(EDGE_OVERLAY_PANEL_COLUMN_SIDE_MARGIN_PX)
        max_width = max(1, int(np.floor(column_width_px)) - 2 * column_margin)

        scale = min(target_wall_height / source_h, max_width / source_w)
        output_h = max(1, int(round(source_h * scale)))
        output_w = max(1, int(round(source_w * scale)))

        resized = cv2.resize(
            overlay, (output_w, output_h),
            interpolation=EDGE_OVERLAY_PANEL_INTERPOLATION
        )
        if resized.dtype != np.uint16:
            raise TypeError('Resized overlay unexpectedly lost uint16 depth.')

        left_panel = center_x - output_w // 2
        top_panel = wall_y0 + (target_wall_height - output_h) // 2
        right_panel = left_panel + output_w
        bottom_panel = top_panel + output_h

        if not (0 <= left_panel < right_panel <= width_px and
                0 <= top_panel < bottom_panel <= height_px):
            raise RuntimeError('One of the overlay crops would fall outside the panel.')

        panel[top_panel:bottom_panel, left_panel:right_panel] = resized

    font = load_panel_font()
    mask = Image.new('L', (width_px, height_px), 0)
    texts = [f"Layer {item['layer']}" for item in items]
    original_text_width = int(np.ceil(max(font.getlength(t) for t in texts))) + 12
    label_width = min(original_text_width, max(1, int(column_width_px) - 12))

    for j, label in enumerate(texts):
        center_x = int(round((j + 0.5) * column_width_px))
        label_mask = Image.new(
            'L',
            (original_text_width, int(EDGE_OVERLAY_PANEL_TEXT_AREA_HEIGHT_PX)),
            0
        )
        ImageDraw.Draw(label_mask).text(
            (original_text_width // 2, int(EDGE_OVERLAY_PANEL_LABEL_TOP_PX)),
            label,
            fill=255,
            font=font,
            anchor='mt'
        )
        if label_width < original_text_width:
            label_mask = label_mask.resize(
                (label_width, label_mask.height),
                Image.Resampling.LANCZOS
            )
        mask.paste(label_mask, (center_x - label_mask.width // 2, 0))

    mask_array = np.asarray(mask, dtype=np.uint16)
    for channel in range(3):
        panel[:, :, channel] = (
            (panel[:, :, channel].astype(np.uint32)
             * (255 - mask_array.astype(np.uint32)) + 127) // 255
        ).astype(np.uint16)

    if not cv2.imwrite(
        str(path), panel,
        [cv2.IMWRITE_PNG_COMPRESSION, EDGE_OVERLAY_PANEL_PNG_COMPRESSION]
    ):
        raise OSError(f'Unable to write 16-bit edge-overlay panel: {path}')

    add_png_dpi_metadata(path, EDGE_OVERLAY_PANEL_DPI)

    check = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if check is None or check.dtype != np.uint16 or check.shape != panel.shape:
        raise RuntimeError(
            f'Saved edge-overlay panel did not retain 16-bit color depth: {path}'
        )

    print(f'Saved edge-overlay panel: {path.name} '
          f'({width_px}x{height_px} px, {EDGE_OVERLAY_PANEL_DPI} DPI, '
          f'{len(items)} overlays)')


def _smooth_for_cad(left_mm, right_mm, y_mm):
    """Prepare continuous measured curves, retaining global mean edges per layer.

    This is *not* a nominal-width correction. Width and drift vary by layer.
    Smoothing can suppress real small-scale variation; tune it with overlays.
    """
    left = np.asarray(left_mm, dtype=np.float64).copy()
    right = np.asarray(right_mm, dtype=np.float64).copy()
    y = np.asarray(y_mm, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] < 4:
        raise ValueError('Expected 2D left/right contours [layers, y samples].')
    if len(y) != left.shape[1] or np.any(np.diff(y) <= 0):
        raise ValueError('Wall-length coordinates must increase strictly.')
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise RuntimeError('Contour data contain NaN/Inf; inspect tracking output.')
    if np.any(right <= left):
        raise RuntimeError('Detected left/right edges cross before CAD processing.')
    mean_left = left.mean(axis=1)
    mean_right = right.mean(axis=1)
    dy = float(np.median(np.diff(y)))
    if CAD_LENGTH_SMOOTH_SIGMA_MM > 0:
        sigma_samples = CAD_LENGTH_SMOOTH_SIGMA_MM / dy
        left = gaussian_filter1d(left, sigma_samples, axis=1, mode='nearest')
        right = gaussian_filter1d(right, sigma_samples, axis=1, mode='nearest')
    if CAD_BUILD_SMOOTH_SIGMA_LAYERS > 0:
        left = gaussian_filter1d(left, CAD_BUILD_SMOOTH_SIGMA_LAYERS,
                                 axis=0, mode='nearest')
        right = gaussian_filter1d(right, CAD_BUILD_SMOOTH_SIGMA_LAYERS,
                                  axis=0, mode='nearest')
    # Retain each original detected layer's mean edges/width/center EXACTLY.
    left += (mean_left - left.mean(axis=1))[:, None]
    right += (mean_right - right.mean(axis=1))[:, None]
    target_y = np.linspace(float(y[0]), float(y[-1]), int(CAD_LENGTH_STATIONS))
    left_fit = np.stack([np.interp(target_y, y, row) for row in left])
    right_fit = np.stack([np.interp(target_y, y, row) for row in right])
    # Account for sampling when re-anchoring CAD station curves too.
    left_fit += (mean_left - left_fit.mean(axis=1))[:, None]
    right_fit += (mean_right - right_fit.mean(axis=1))[:, None]
    if np.min(right_fit - left_fit) <= CAD_MIN_WIDTH_MM:
        raise RuntimeError('CAD smoothing caused a non-positive or too-thin region. '
                           'Reduce CAD smoothing and inspect source overlays.')
    return left_fit, right_fit, target_y


def _section_wire(left_row, right_row, y_mm, z_mm):
    """Closed planar wire: smooth left edge + two straight ends + smooth right."""
    left_points = [cq.Vector(float(x), float(y), float(z_mm))
                   for x, y in zip(left_row, y_mm)]
    right_points = [cq.Vector(float(x), float(y), float(z_mm))
                    for x, y in zip(right_row, y_mm)]
    edges = [
        cq.Edge.makeSpline(left_points),
        cq.Edge.makeLine(left_points[-1], right_points[-1]),
        cq.Edge.makeSpline(right_points[::-1]),
        cq.Edge.makeLine(right_points[0], left_points[0]),
    ]
    wire = cq.Wire.assembleEdges(edges)
    if not wire.IsClosed():
        raise RuntimeError(f'CAD wire at build height {z_mm:.4f} mm is open.')
    return wire


def loft_smooth_cad_step(left_mm, right_mm, y_mm, layer_thickness_mm):
    """Build an OCC solid B-rep by lofting spline wires; NO STL/mesh is made.

    Each measured layer is a section at its slab midpoint. Extra end sections
    close the solid at z=0 and z=n*thickness, ensuring correct build height.
    Non-ruled ThruSections yields smooth BSpline faces, not triangular facets.
    """
    l, r, yy = _smooth_for_cad(left_mm, right_mm, y_mm)
    n = len(l)
    if n < 2:
        raise RuntimeError('At least two measured layers required for smooth loft.')
    h = float(layer_thickness_mm)
    zs = [0.0] + [(i + 0.5) * h for i in range(n)] + [n * h]
    ls = [l[0]] + list(l) + [l[-1]]
    rs = [r[0]] + list(r) + [r[-1]]
    wires = [_section_wire(L, R, yy, z) for L, R, z in zip(ls, rs, zs)]
    print(f'CAD: lofting {len(wires)} smooth closed planar sections...')
    solid = cq.Solid.makeLoft(wires, ruled=False)
    if not solid.isValid() or len(solid.Solids()) != 1 or solid.Volume() <= 0:
        raise RuntimeError('STEP B-rep is not a valid single solid. '
                           'Try reducing CAD smoothing or station count.')
    bounds = solid.BoundingBox()
    if abs(bounds.zlen - n * h) > max(1e-3, 0.02*n*h):
        raise RuntimeError(f'Unexpected CAD height {bounds.zlen} mm; '
                           f'expected {n*h} mm.')
    return solid, (l, r, yy)


def save_gray_cad_preview(solid, path):
    """Save a shaded preview; tessellation is for rendering ONLY, not a mesh file."""
    nodes, facets = solid.tessellate(float(CAD_PREVIEW_TESSELLATION_MM), 0.25)
    if not facets:
        raise RuntimeError('CAD solid preview has no renderable facets.')
    pts = np.array([[p.x, p.y, p.z] for p in nodes], dtype=float)
    tri = np.asarray(facets, dtype=int)
    points = pts[tri]
    ext = solid.BoundingBox()
    # Visual exaggeration only; STEP coordinates are NOT scaled.
    scale = np.array([max(1., 7. / max(ext.xlen, 0.10)),
                      1., max(1., 5. / max(ext.zlen, 0.03))])
    position = (points - pts.mean(axis=0)) * scale
    az, el = np.deg2rad(-62), np.deg2rad(27)
    u = np.array([np.cos(az), -np.sin(az), 0])
    v = np.array([-np.sin(el)*np.sin(az), -np.sin(el)*np.cos(az), np.cos(el)])
    camera = np.array([np.cos(el)*np.sin(az), np.cos(el)*np.cos(az), np.sin(el)])
    projected = np.stack((position@u, position@v), axis=-1)
    order = np.argsort((position@camera).mean(axis=1))
    # Smooth gray shading from local normals; NEVER draw triangle edges.
    na = np.cross(points[:,1]-points[:,0], points[:,2]-points[:,0])
    norms = np.maximum(np.linalg.norm(na, axis=1, keepdims=True), 1e-15)
    cos = np.abs((na/norms) @ np.array([0.2, -0.5, 0.84]))
    shade = np.clip(0.44 + 0.37*cos, 0.0, 1.0)
    colors = np.stack((shade, shade, shade), axis=1)
    fig, ax = plt.subplots(figsize=(13, 7))
    patches = PolyCollection(projected[order], facecolors=colors[order],
                             edgecolors='none', linewidths=0,
                             antialiaseds=False)
    ax.add_collection(patches)
    xy = projected.reshape(-1,2)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    pad = .06 * max(float(np.max(hi-lo)), 1.)
    ax.set_xlim(lo[0]-pad, hi[0]+pad)
    ax.set_ylim(lo[1]-pad, hi[1]+pad)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Smooth measured-edge LPBF wall (CAD STEP B-rep preview)\n'
                 'Thickness/build-height visually exaggerated', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_reconstruction_tables(out_dir,paths,tracking,contour_ys,left_px,right_px,mm_per_px,y_mm,diagnostics):
    with (out_dir/'reconstruction_edge_profiles.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['layer','filename','sample_y_px','length_y_mm','left_rotated_px',
                         'right_rotated_px','center_rotated_px','width_mm'])
        for k,p in enumerate(paths):
            for j,y in enumerate(contour_ys):
                l=float(left_px[k,j]);r=float(right_px[k,j])
                writer.writerow([k+1,p.name,float(y),float(y_mm[j]),l,r,(l+r)/2,
                                 (r-l)*mm_per_px])
    with (out_dir/'reconstruction_per_layer_summary.csv').open('w',newline='',encoding='utf8') as f:
        fields=['layer','filename','status','center_rotated_px',
                'shift_from_previous_layer_mm','coarse_width_mm','refined_average_width_mm',
                'refined_width_std_mm','valid_row_fraction','rowwise_status']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for k,(row,diag) in enumerate(zip(tracking,diagnostics)):
            writer.writerow({'layer':k+1,'filename':paths[k].name,
                  'status':row['status'],'center_rotated_px':row['center_rotated_px'],
                  'shift_from_previous_layer_mm':row.get('shift_from_previous_layer_mm',float('nan')),
                  'coarse_width_mm':row['detected_width_mm'],
                  'refined_average_width_mm':np.mean(right_px[k]-left_px[k])*mm_per_px,
                  'refined_width_std_mm':np.std(right_px[k]-left_px[k])*mm_per_px,
                  'valid_row_fraction':diag.get('valid_row_fraction',0),
                  'rowwise_status':diag['rowwise_status']})


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    RECON_DIR.mkdir(parents=True,exist_ok=True)
    overlay_dir=RECON_DIR/'edge_overlays'
    if SAVE_EDGE_OVERLAYS: overlay_dir.mkdir(parents=True,exist_ok=True)
    panel_dir = OUTPUT / 'boxed_layer_panels_reference_style_10walls_16bit'
    panel_items = []
    if SAVE_BOXED_LAYER_PANELS:
        panel_dir.mkdir(parents=True, exist_ok=True)
    overlay_panel_dir = RECON_DIR / 'edge_overlay_panels_10perpanel'
    overlay_panel_items = []
    if SAVE_EDGE_OVERLAY_PANELS:
        overlay_panel_dir.mkdir(parents=True, exist_ok=True)
    rotated_frame_dir = OUTPUT / 'rotated_full_frames'
    if SAVE_ROTATED_FULL_IMAGES:
        rotated_frame_dir.mkdir(parents=True, exist_ok=True)
    if not REFERENCE.is_file():
        raise FileNotFoundError(f'Reference PNG not found: {REFERENCE}\n'
                                'Check 1mm versus 1.0mm folder and image name.')
    layers=discover_layers()
    if len(layers)!=EXPECTED_LAYER_COUNT:
        raise RuntimeError(f'Expected {EXPECTED_LAYER_COUNT} layers but found {len(layers)}. '
                           'Do not silently omit building layers in the 3D model.')
    _,ref_bgr=read_image(REFERENCE)
    reference_shape=ref_bgr.shape[:2]
    geom=reference_geometry(ref_bgr)
    del ref_bgr
    mm_per_px=(NOMINAL_WIDTH_MM/geom['width_px'] if PIXEL_SIZE_X_MM is None
               else float(PIXEL_SIZE_X_MM))
    mm_y=(NOMINAL_LENGTH_MM/max(1,(geom['y1']-geom['y0']-1)) if PIXEL_SIZE_Y_MM is None
          else float(PIXEL_SIZE_Y_MM))
    y0,y1=int(geom['y0']),int(geom['y1'])
    sample_y=np.arange(y0,y1,max(1,int(ROW_SAMPLE_STEP_PX)),dtype=float)
    if len(sample_y)==0 or sample_y[-1]!=y1-1:
        sample_y=np.r_[sample_y,float(y1-1)]
    y_mm=(sample_y-y0)*mm_y
    (OUTPUT / 'rotation_and_scale_metadata.txt').write_text(
        'Geometric correction: true rigid rotation (not shear)\n'
        f'Original fitted dx/dy = {geom["slope"]:+.10f}\n'
        f'OpenCV CCW rotation angle (degrees) = {geom["rotation_deg"]:+.10f}\n'
        f'Original width estimate (horizontal px) = {geom["original_width_px"]:.6f}\n'
        f'Rotated width estimate (perpendicular px) = {geom["width_px"]:.6f}\n'
        f'Rotated reference center x (px) = {geom["center"]:.6f}\n'
        f'Rotated reference y interval [start,end) = [{y0},{y1})\n'
        f'Physical transverse scale (mm/rotated px) = {mm_per_px:.10f}\n'
        f'Physical longitudinal scale (mm/rotated px) = {mm_y:.10f}\n'
        f'Image interpolation = {ROTATION_INTERPOLATION} (OpenCV flag)\n'
        'WARNING: INTER_LINEAR interpolates intensity levels; raw source PNG is unchanged.\n',
        encoding='utf-8')
    prev=float(geom['center']);previous_index=None
    rows=[];diagnostics=[];left_profiles=[];right_profiles=[]
    print(f'Found {len(layers)} images: {layers[0].name} to {layers[-1].name}')
    print(f'Rotated reference width={geom["width_px"]:.2f} px; xscale={mm_per_px:.8f} mm/px')
    print(f'Original guide slope={geom["slope"]:.6f}; rigid rotation={geom["rotation_deg"]:+.5f} deg; 3D wall length={y_mm[-1]:.3f} mm; '
          f'build height={len(layers)*LAYER_THICKNESS_MM:.3f} mm')
    for i,p in enumerate(layers,1):
        gray=read_gray_unchanged(p)
        if gray.shape[:2] != reference_shape:
            raise ValueError(f"{p.name}: image shape {gray.shape[:2]} != reference {reference_shape}")
        if SAVE_ROTATED_FULL_IMAGES:
            rotated_frame = rotate_image(gray, geom)
            rotated_path = rotated_frame_dir / p.name
            if not cv2.imwrite(str(rotated_path), rotated_frame):
                raise OSError(f'Unable to save rotated optical PNG: {rotated_path}')
            del rotated_frame
        try:
            if MEMORY_EFFICIENT_PROFILE:
                measurement,_=profile_edges_low_memory(gray,geom,prev)
            else:
                measurement,_=profile_edges(gray,geom,prev)   # complete-frame global tracking
        except RuntimeError as e:
            rows.append({'layer':i,'filename':p.name,'status':'FAILED'})
            print(f'Layer {i:02d} tracking FAILED: {e}')
            if STOP_IF_TRACKING_FAILED:
                raise RuntimeError(f'Reconstruction aborted: global tracking failed at layer {i}.') from e
            continue
        c=float(measurement['center'])
        if i==1:
            step_px=0.0;status='FIRST_FRAME'
        elif previous_index==i-1:
            step_px=c-prev
            status='REVIEW large step' if abs(step_px)>MAX_CENTER_STEP_PX else 'OK'
        else:
            step_px=float('nan');status='REVIEW missing immediately previous detection'
        record={'layer':i,'filename':p.name,'status':status,
                'center_rotated_px':c,'shift_from_previous_layer_px':step_px,
                'shift_from_previous_layer_mm':step_px*mm_per_px,
                'step_from_previous_px':step_px,
                'detected_width_px':measurement['width_px'],
                'detected_width_mm':measurement['width_px']*mm_per_px,
                'fixed_box_width_px':geom['width_px'],
                'fixed_box_width_mm':NOMINAL_WIDTH_MM,
                'blue_guide_y_span_px':y1-y0,
                'edge_left_rotated_px':measurement['left'],
                'edge_right_rotated_px':measurement['right'],
                'profile_score':measurement['score']}
        if RECONSTRUCTION_MODE=='layer_average':
            l=np.full(sample_y.shape,float(measurement['left']))
            r=np.full(sample_y.shape,float(measurement['right']))
            diag={'valid_row_fraction':float('nan'),'rowwise_status':'LAYER_AVERAGE_ONLY'}
            strip=None;xs=None
        elif RECONSTRUCTION_MODE=='rowwise':
            try:
                l,r,diag,strip,xs=rowwise_contours(gray,geom,measurement,sample_y)
            except RuntimeError as e:
                if not ALLOW_FLAGGED_ROW_FALLBACK:
                    raise RuntimeError(f'Layer {i} rowwise edge extraction failed: {e}') from e
                l=np.full(sample_y.shape,float(measurement['left']))
                r=np.full(sample_y.shape,float(measurement['right']))
                diag={'valid_row_fraction':0.0,'rowwise_status':'FALLBACK_COARSE_EDGES'}
                print(f'  REVIEW layer {i}: fallback to global average edges: {e}')
                strip=None;xs=None
        else:
            raise ValueError('RECONSTRUCTION_MODE must be rowwise or layer_average')
        if SAVE_EDGE_OVERLAYS:
            # Re-sample ONLY the visualization backdrop with nearest neighbor,
            # preserving original uint16 optical intensity codes. The bilinear
            # row-wise tracking strip above is untouched and remains the basis
            # of every measured contour and the reconstructed STEP solid.
            if strip is None:
                pad=max(24,ROW_EDGE_SEARCH_PX+12)
                overlay_x0 = int(np.floor(measurement['left']-pad))
                overlay_x1 = int(np.ceil(measurement['right']+pad))+1
            else:
                overlay_x0 = int(round(xs[0]))
                overlay_x1 = overlay_x0 + strip.shape[1]
            overlay_strip, _, overlay_xs = rotated_strip(
                gray, geom, overlay_x0, overlay_x1, y0, y1,
                interpolation=EDGE_OVERLAY_INTERPOLATION
            )
            overlay_path = overlay_dir/f'{p.stem}_edges.png'
            save_contour_overlay(overlay_strip, sample_y, l, r,
                                 overlay_xs, geom, c,
                                 overlay_path)
            if SAVE_EDGE_OVERLAY_PANELS:
                overlay_panel_items.append({
                    'layer': i,
                    'path': overlay_path
                })
                if len(overlay_panel_items) == max(1, int(EDGE_OVERLAY_PANEL_SIZE)):
                    first = overlay_panel_items[0]['layer']
                    last = overlay_panel_items[-1]['layer']
                    save_edge_overlay_panel(
                        overlay_panel_items,
                        overlay_panel_dir / f'edge_overlay_panel_layers_{first:02d}_to_{last:02d}.png'
                    )
                    overlay_panel_items.clear()
            del overlay_strip
        # Reference-script crop & blue box, using rigid rotation and native
        # 12-bit-in-uint16 image data. Ten layers per 5 x 2 inch panel.
        # This is display-only and does not change tracking or CAD.
        if SAVE_BOXED_LAYER_PANELS:
            panel_items.append(make_boxed_panel_item(gray, geom, measurement,
                                                     i, p))
            if len(panel_items) == max(1, int(PANEL_SIZE)):
                first = panel_items[0]['layer']
                last = panel_items[-1]['layer']
                save_boxed_layer_panel(panel_items, panel_dir /
                    f'boxed_panel_layers_{first:02d}_to_{last:02d}.png')
                panel_items.clear()
        rows.append(record);left_profiles.append(l);right_profiles.append(r);diagnostics.append(diag)
        prev=c;previous_index=i
        print(f'Layer {i:02d}: global center={c:.2f} px | width={record["detected_width_mm"]:.4f} mm | '
              f'incremental shift={record["shift_from_previous_layer_mm"]:+.5f} mm | '
              f'{diag["rowwise_status"]} | {status}')
        del gray
    if SAVE_BOXED_LAYER_PANELS and panel_items:
        first = panel_items[0]['layer']
        last = panel_items[-1]['layer']
        save_boxed_layer_panel(panel_items, panel_dir /
            f'boxed_panel_layers_{first:02d}_to_{last:02d}.png')
        panel_items.clear()
    if SAVE_EDGE_OVERLAY_PANELS and overlay_panel_items:
        first = overlay_panel_items[0]['layer']
        last = overlay_panel_items[-1]['layer']
        save_edge_overlay_panel(
            overlay_panel_items,
            overlay_panel_dir / f'edge_overlay_panel_layers_{first:02d}_to_{last:02d}.png'
        )
        overlay_panel_items.clear()
    if len(left_profiles)!=len(layers):
        raise RuntimeError('Missing layer(s): cannot make a measured 40-layer solid safely.')
    # Save the global-tracking statistics/graphs and their table.
    with (OUTPUT/'automatic_tracking_measurements.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    x_index=[r['layer'] for r in rows]
    chart(x_index,[r['shift_from_previous_layer_mm'] for r in rows],
          'shift_vs_layer_mm.png','Incremental shift: current minus previous layer (mm)',0)
    chart(x_index,[r['shift_from_previous_layer_px'] for r in rows],
          'shift_vs_layer_px.png','Incremental shift: current minus previous layer (pixels)',0)
    chart(x_index,[r['detected_width_mm'] for r in rows],
          'detected_width_vs_layer_mm.png','Detected wall width (mm)',NOMINAL_WIDTH_MM)
    save_mean_shift_summary(rows,len(layers),'shift_from_previous_layer_mm',
                            'Incremental displacement from the immediately preceding frame')
    left_px=np.stack(left_profiles,axis=0)
    right_px=np.stack(right_profiles,axis=0)
    # One FIXED transverse origin for ALL layers in the rotated coordinate system.
    # Do NOT subtract the current layer's own center: that would erase drift.
    left_mm=(left_px-float(geom['center']))*mm_per_px
    right_mm=(right_px-float(geom['center']))*mm_per_px
    solid, (cad_l, cad_r, cad_y) = loft_smooth_cad_step(
        left_mm, right_mm, y_mm, LAYER_THICKNESS_MM)
    step_file = RECON_DIR / f'lpbf_wall_measured_edges_{len(layers)}layers_smooth.step'
    cq.exporters.export(solid, str(step_file), exportType='STEP', unit='MM')
    print(f'Wrote genuine CAD STEP solid: {step_file}')
    np.savez_compressed(RECON_DIR/'measured_contours.npz',
                        sample_y_px=sample_y, y_mm=y_mm,
                        left_rotated_px=left_px, right_rotated_px=right_px,
                        left_mm=left_mm, right_mm=right_mm,
                        cad_left_mm=cad_l, cad_right_mm=cad_r, cad_y_mm=cad_y,
                        layer_thickness_mm=LAYER_THICKNESS_MM)
    save_reconstruction_tables(RECON_DIR, layers, rows, sample_y,
                               left_px, right_px, mm_per_px, y_mm, diagnostics)
    if CAD_SAVE_PREVIEW:
        try:
            save_gray_cad_preview(solid,
                RECON_DIR/f'lpbf_wall_measured_edges_{len(layers)}layers_smooth_gray.png')
        except Exception as exc:
            print(f'Preview was skipped (STEP file is intact): {exc}')
    bounds=solid.BoundingBox()
    message=(f'Exported CAD B-rep solid: valid={solid.isValid()}, '
             f'solids={len(solid.Solids())}, faces={len(solid.Faces())}, '
             f'volume={solid.Volume():.6f} mm^3, '
             f'height={bounds.zlen:.4f} mm, length={bounds.ylen:.4f} mm, '
             f'width envelope={bounds.xlen:.4f} mm')
    print('\n'+message)
    print('Only the measured-width STEP solid was generated (NO STL or PLY).')
    print('Inspect edge_overlays and rowwise_status before using the STEP solid.')
    print('3D outputs:',RECON_DIR)
    (RECON_DIR/'reconstruction_summary.txt').write_text(
        message+'\n'+'Nominal width used for approximate transverse calibration and reference width constraints.\n'
        +'Current-vs-previous-layer global tracking and width/gradient penalties retained.\n'
        +'The mean of each refined contour is anchored to its global measured edge.\n'
        +'Smooth spline loft exported as one CAD STEP B-rep (no STL).\n'
        +'Rigid rotation uses common reference angle for all layers.\n'
        +'No stationary-background registration: camera motion can imitate wall drift.\n',
        encoding='utf8')

if __name__=='__main__':
    main()
