"""Stage 6: Residual hole inpainting via LaMa (and optional E2FGVI)."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .utils.mask_utils import remove_small_components
from .utils.viz_utils import make_panel, save_debug


def inpaint_residuals(
    fused_frame: np.ndarray,
    residual_mask: np.ndarray,
    protect_mask: np.ndarray,
    cfg: dict,
    frame_idx: int = 0,
    background_estimate: np.ndarray | None = None,
) -> np.ndarray:
    """Fill residual holes in the fused frame.

    Args:
        fused_frame:          HxWx3 BGR uint8 (may contain net artefacts where residual_mask is set).
        residual_mask:        HxW uint8 (255 = needs inpainting).
        protect_mask:         HxW uint8 (255 = must not be modified).
        cfg:                  Full pipeline config dict.
        frame_idx:            For debug naming.
        background_estimate:  Optional HxWx3 float32 RGB [0,1] background from PyMatting.
                              When provided, pre-fills residual regions before cv2 inpaint,
                              giving much better results for large net-covered areas.

    Returns:
        HxWx3 BGR uint8 inpainted frame.
    """
    s6 = cfg["stage6_inpaint"]

    # Filter: remove protected pixels, tiny holes, and oversized blobs.
    # Large blobs cannot be filled well by cv2.inpaint (produces gray smear);
    # they are handled downstream by decontaminate_net saturation suppression.
    inpaint_mask = _filter_inpaint_mask(
        residual_mask, protect_mask,
        min_area=s6["lama_min_hole_area"],
        max_area=s6.get("cv2_max_hole_area", 0),
    )

    if inpaint_mask.max() == 0:
        return fused_frame  # nothing to inpaint

    if s6["method"] == "none":
        return fused_frame

    # Pre-fill residual regions with background estimate when available.
    # This dramatically improves cv2.inpaint results on large masked areas
    # because the algorithm only needs to smooth boundaries, not fill from edges inward.
    if background_estimate is not None:
        fused_frame = _prefill_with_background(fused_frame, inpaint_mask, background_estimate)
        # After pre-filling interior, only blend the boundary ring
        inpaint_mask = _boundary_ring(inpaint_mask, ring_px=s6.get("cv2_inpaint_radius", 20))

    if s6["method"] == "cv2":
        if inpaint_mask.max() == 0:
            return fused_frame
        return _run_cv2_inpaint(fused_frame, inpaint_mask, cfg)

    if s6["method"] == "lama":
        try:
            return _run_lama(fused_frame, inpaint_mask, cfg)
        except Exception as e:
            print(f"[stage6] LaMa failed ({e}), falling back to cv2.inpaint.")
            if inpaint_mask.max() == 0:
                return fused_frame
            return _run_cv2_inpaint(fused_frame, inpaint_mask, cfg)

    return fused_frame


def decontaminate_net(
    frame: np.ndarray,
    alpha: np.ndarray,
    protect_mask: np.ndarray,
    cfg: dict,
    green_conf: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove green net using chroma-key spill removal + thin-fiber inpainting.

    Uses green spill suppression (standard in chroma keying) rather than
    compositing inversion. Stable for all alpha values — no division involved.

    For each pixel the "green spill" is the excess green beyond the average of
    R and B channels.  We remove that spill scaled by alpha:

        spill    = max(G - (R+B)/2, 0)
        G_out    = G - α·spill
        R_out    = R + α·spill·0.5   (compensate luminance)
        B_out    = B + α·spill·0.5

    Semi-transparent pixels (α in [0.1, alpha_hi]) have the green tint
    proportionally removed while preserving structural detail.

    Truly-opaque fiber pixels (α > alpha_hi) are added to an inpaint mask —
    there is nothing to see through them so we propagate surrounding clean
    context inward via cv2.inpaint.

    Args:
        frame:        HxWx3 BGR uint8 input.
        alpha:        HxW float32 net alpha matte [0,1].
        protect_mask: HxW uint8 (255 = scaffold tube, must not modify).
        cfg:          Full pipeline config dict.

    Returns:
        (decontaminated_frame, fiber_inpaint_mask)
    """
    s6 = cfg["stage6_inpaint"]
    alpha_hi = s6.get("decontam_alpha_hi", 0.75)  # above → opaque fiber, inpaint

    # Work in HSV — suppress saturation of net-green pixels scaled by alpha.
    # The key constraint: require HIGH saturation (S > sat_thresh) to distinguish
    # the synthetic safety net (very saturated green, S≈150-230) from natural
    # vegetation (lower saturation, S≈60-120). This preserves trees and shrubs.
    sat_thresh = s6.get("decontam_sat_thresh", 100)  # min S (0-255) to treat as net

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]

    # Net pixels: green hue band AND high saturation
    net_green = (hue >= 35) & (hue <= 85) & (sat > sat_thresh)

    # Suppression factor: use max(alpha, green_conf) so that even when PyMatting's
    # alpha is unreliable (e.g. whole frame is net-covered), the green_conf still
    # drives strong suppression in clearly-green regions.
    suppress_factor = np.clip(alpha, 0.0, 1.0)
    if green_conf is not None:
        suppress_factor = np.maximum(suppress_factor, np.clip(green_conf, 0.0, 1.0))

    # Minimum suppression floor for confirmed net-green pixels: even semi-transparent
    # net areas (α≈0.3, green_conf≈0.4) should be pushed hard toward gray.
    # Without this floor, ~50% saturation remains leaving a visible teal tint.
    min_suppress = s6.get("decontam_min_suppress", 0.7)
    suppress = net_green.astype(np.float32) * np.maximum(suppress_factor, min_suppress)
    hsv[:, :, 1] = np.clip(sat * (1.0 - suppress), 0.0, 255.0)

    result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Protected scaffold-tube pixels: restore structure from original.
    # Pure tube pixels (not net_green) are fully restored.
    # Tube pixels that are also net-green get a lighter desaturation to reduce
    # green tint while keeping structural detail (30% suppress instead of full).
    result[protect_mask > 0] = frame[protect_mask > 0]
    tube_net = (protect_mask > 0) & net_green
    if tube_net.any():
        protect_suppress = s6.get("decontam_protect_suppress", 0.3)
        tube_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        tube_hsv[:, :, 1][tube_net] = np.clip(
            tube_hsv[:, :, 1][tube_net] * (1.0 - protect_suppress), 0.0, 255.0
        )
        result[tube_net] = cv2.cvtColor(tube_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)[tube_net]

    # Fiber inpaint mask: opaque net pixels that are still strongly green after suppression.
    # Use a SMALL morphological open to remove tiny isolated pixels, keeping only
    # genuine opaque-fiber regions. Inpainting these with radius=15 propagates the
    # surrounding (already desaturated) context inward.
    fiber_mask = (net_green & (alpha > alpha_hi) & (protect_mask == 0)).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fiber_mask = cv2.morphologyEx(fiber_mask, cv2.MORPH_OPEN, k3)

    return result, fiber_mask


def _prefill_with_background(
    frame: np.ndarray,
    mask: np.ndarray,
    background_rgb: np.ndarray,
) -> np.ndarray:
    """Replace masked pixels with the PyMatting background estimate.

    Also desaturates any residual green tint in the replaced region —
    PyMatting's background estimate can inherit green contamination from
    semi-transparent net pixels.
    """
    result = frame.copy()
    bg_bgr = cv2.cvtColor(
        (background_rgb * 255).clip(0, 255).astype(np.uint8),
        cv2.COLOR_RGB2BGR,
    )
    result[mask > 0] = bg_bgr[mask > 0]

    # Desaturate residual green tint in the filled region
    hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
    green_hue = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85)
    residual_green = (mask > 0) & green_hue
    if residual_green.any():
        # Reduce saturation of green pixels in filled area by 80%
        hsv[residual_green, 1] *= 0.2
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return result


def _boundary_ring(mask: np.ndarray, ring_px: int) -> np.ndarray:
    """Return only the boundary ring of a binary mask (dilated - eroded interior).

    The interior of large holes is pre-filled; we only need cv2.inpaint to blend
    the seam between pre-filled and surrounding original pixels.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_px * 2 + 1, ring_px * 2 + 1))
    dilated = cv2.dilate(mask, kernel, iterations=1)
    eroded = cv2.erode(mask, kernel, iterations=1)
    return cv2.subtract(dilated, eroded)


def _run_cv2_inpaint(
    image: np.ndarray,
    mask: np.ndarray,
    cfg: dict,
) -> np.ndarray:
    """Fast inpainting using OpenCV Telea algorithm.

    Good for small residual holes after temporal fusion.
    No external dependencies beyond OpenCV.
    """
    radius = cfg["stage6_inpaint"].get("cv2_inpaint_radius", 5)
    return cv2.inpaint(image, mask, inpaintRadius=radius, flags=cv2.INPAINT_TELEA)


def _filter_inpaint_mask(
    residual_mask: np.ndarray,
    protect_mask: np.ndarray,
    min_area: int,
    max_area: int = 0,
) -> np.ndarray:
    """Remove protected regions, tiny components, and oversized blobs from residual mask.

    Large residual blobs (> max_area) are excluded: cv2.inpaint smears over large
    areas producing gray blobs. Those regions are handled downstream by decontaminate_net.
    """
    mask = residual_mask.copy()
    mask[protect_mask > 0] = 0                         # don't touch protected pixels
    mask = remove_small_components(mask, min_area)      # drop tiny holes

    if max_area > 0 and mask.max() > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] > max_area:
                mask[labels == lbl] = 0                 # drop oversized blobs

    return mask


def _run_lama(
    image: np.ndarray,
    mask: np.ndarray,
    cfg: dict,
) -> np.ndarray:
    """Call LaMa inference via subprocess.

    Saves image + mask to a temp directory, runs lama/bin/predict.py,
    reads back and returns the result.
    """
    s6 = cfg["stage6_inpaint"]
    lama_repo = s6["lama_repo"]
    checkpoint = s6["lama_checkpoint"]
    lama_config = s6["lama_config"]

    if not Path(lama_repo).exists():
        raise FileNotFoundError(
            f"LaMa repo not found at {lama_repo}.\n"
            f"Run: git clone https://github.com/advimman/lama {lama_repo}"
        )
    if not Path(checkpoint).exists():
        raise FileNotFoundError(
            f"LaMa checkpoint not found at {checkpoint}.\n"
            "Download big-lama from the LaMa releases page."
        )

    with tempfile.TemporaryDirectory(prefix="scaffold_lama_") as tmp:
        img_path = os.path.join(tmp, "image.png")
        mask_path = os.path.join(tmp, "image_mask.png")
        out_dir = os.path.join(tmp, "out")
        Path(out_dir).mkdir()

        cv2.imwrite(img_path, image)
        cv2.imwrite(mask_path, mask)

        # Use os_env Python which has torch + all LaMa deps
        lama_python = s6.get(
            "lama_python",
            "/opt/homebrew/anaconda3/envs/os_env/bin/python",
        )
        cmd = [
            lama_python, os.path.join(lama_repo, "bin", "predict.py"),
            f"model.path={checkpoint}",
            f"indir={tmp}",
            f"outdir={out_dir}",
            "dataset.img_suffix=.png",
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = lama_repo

        result = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if result.returncode != 0:
            raise RuntimeError(f"LaMa predict.py failed:\n{result.stderr}")

        # LaMa writes <basename>.png (without _mask suffix)
        out_path = os.path.join(out_dir, "image.png")
        if not Path(out_path).exists():
            candidates = list(Path(out_dir).glob("*.png"))
            if not candidates:
                raise FileNotFoundError("LaMa produced no output files")
            out_path = str(candidates[0])

        inpainted = cv2.imread(out_path)
        if inpainted is None:
            raise RuntimeError(f"Could not read LaMa output at {out_path}")

        # Resize if LaMa changed resolution
        if inpainted.shape[:2] != image.shape[:2]:
            inpainted = cv2.resize(inpainted, (image.shape[1], image.shape[0]))

        return inpainted


def inpaint_video_e2fgvi(
    frames: list[np.ndarray],
    masks: list[np.ndarray],
    cfg: dict,
) -> list[np.ndarray]:
    """Optional: batch temporal inpainting via E2FGVI (CC BY-NC 4.0).

    Only called when cfg['stage6_inpaint']['e2fgvi_enabled'] is True.
    Falls back to per-frame LaMa results if E2FGVI is unavailable.
    """
    s6 = cfg["stage6_inpaint"]
    if not s6.get("e2fgvi_enabled", False):
        return frames

    e2fgvi_repo = s6["e2fgvi_repo"]
    if not Path(e2fgvi_repo).exists():
        print("[stage6] E2FGVI repo not found, skipping temporal inpainting.")
        return frames

    # E2FGVI integration is left as an extension point.
    # To implement: write frames/masks to disk, call E2FGVI/test.py,
    # read back the output sequence.
    print("[stage6] E2FGVI integration placeholder — returning LaMa results.")
    return frames


def save_inpaint_debug(
    fused_frame: np.ndarray,
    inpainted_frame: np.ndarray,
    residual_mask: np.ndarray,
    output_path: str,
    downsample: int = 1,
) -> None:
    """Save 3-panel debug: fused | residual mask | inpainted."""
    mask_vis = (residual_mask > 0).astype(np.uint8) * 255
    panel = make_panel(
        [fused_frame, mask_vis, inpainted_frame],
        ["Fused (pre-inpaint)", "Residual mask", "Inpainted"],
        target_height=400,
    )
    save_debug(panel, output_path, downsample=downsample)
