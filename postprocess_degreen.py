"""Post-processing pass: desaturate residual green blobs in output frames.

Applies after the main pipeline to remove green contamination left in
background-estimate-filled regions. Operates on large connected green
components only (small green areas = natural foliage, kept intact).

Usage:
    python3 postprocess_degreen.py [--frames-dir outputs/frames_out] [--min-blob-area 2000]
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def degreen_frame(
    img: np.ndarray,
    min_blob_area: int = 2000,
    saturation_scale: float = 0.15,
) -> np.ndarray:
    """Desaturate large green blobs in a BGR frame.

    Small green areas (foliage, painted elements) are left untouched.
    Only connected components >= min_blob_area pixels are treated as net residuals.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Detect green pixels in net hue range
    green_mask = cv2.inRange(hsv, np.array([35, 60, 40]), np.array([85, 255, 255]))

    # Morphological close to merge nearby green patches
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)

    # Keep only large connected components (net residuals, not foliage)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    large_green = np.zeros_like(green_mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_blob_area:
            large_green[labels == lbl] = 255

    if large_green.max() == 0:
        return img  # nothing to fix

    # Dilate slightly to catch edges of green blobs
    large_green = cv2.dilate(large_green, kernel, iterations=1)

    # Desaturate the large green blob pixels
    result_hsv = hsv.copy().astype(np.float32)
    result_hsv[large_green > 0, 1] *= saturation_scale
    result = cv2.cvtColor(result_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Smooth the boundary between desaturated and original regions
    boundary_mask = cv2.dilate(large_green, kernel) - cv2.erode(large_green, kernel)
    if boundary_mask.max() > 0:
        blurred = cv2.GaussianBlur(result, (21, 21), 0)
        boundary_3c = np.stack([boundary_mask / 255.0] * 3, axis=-1)
        result = (result.astype(np.float32) * (1 - boundary_3c) +
                  blurred.astype(np.float32) * boundary_3c).astype(np.uint8)

    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Desaturate residual green blobs in pipeline output.")
    p.add_argument("--frames-dir", default="outputs/frames_out", help="Directory of output PNG frames.")
    p.add_argument("--out-dir", default=None, help="Output dir (default: overwrite in-place).")
    p.add_argument("--min-blob-area", type=int, default=2000,
                   help="Minimum connected component area (px) to treat as net residual.")
    p.add_argument("--saturation-scale", type=float, default=0.15,
                   help="Scale factor for green saturation in blob regions (0=fully desaturated).")
    args = p.parse_args()

    frames_dir = Path(args.frames_dir)
    out_dir = Path(args.out_dir) if args.out_dir else frames_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = sorted(frames_dir.glob("frame_*.png"))
    if not frame_paths:
        print(f"No frame_*.png files found in {frames_dir}")
        return

    print(f"Post-processing {len(frame_paths)} frames (min_blob_area={args.min_blob_area})...")
    for path in tqdm(frame_paths, desc="Degreening"):
        img = cv2.imread(str(path))
        if img is None:
            continue
        result = degreen_frame(img, args.min_blob_area, args.saturation_scale)
        cv2.imwrite(str(out_dir / path.name), result)

    print(f"Done → {out_dir}")


if __name__ == "__main__":
    main()
