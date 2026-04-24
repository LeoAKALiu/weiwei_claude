"""Stage 5: Vectorised cross-frame weighted temporal median fusion."""

import cv2
import numpy as np

from .utils.viz_utils import apply_heatmap_overlay, make_panel, save_debug


def fuse_temporal_window(
    ref_frame: np.ndarray,
    aligned_neighbors: list[dict],
    green_confs: list[np.ndarray],
    alphas: list[np.ndarray],
    protect_mask: np.ndarray,
    cfg: dict,
) -> dict:
    """Fuse aligned neighbors into a net-removed reference frame.

    For each pixel:
    - Protected pixels → copy from ref_frame unchanged.
    - Other pixels → weighted median over valid candidate pixels from neighbors.
    - Pixels with too few valid candidates → copy from ref + add to residual_mask.

    Args:
        ref_frame:          HxWx3 BGR uint8 reference frame.
        aligned_neighbors:  List of stage1 result dicts (aligned, confidence, valid, ...).
        green_confs:        Per-neighbor HxW float32 green confidence maps.
        alphas:             Per-neighbor HxW float32 alpha mattes.
        protect_mask:       HxW uint8 binary scaffold protection mask.
        cfg:                Full pipeline config dict.

    Returns:
        dict with:
            fused:           HxWx3 BGR uint8 fused frame.
            residual_mask:   HxW uint8 pixels that need inpainting.
            weight_map:      HxW float32 average effective weight (debug).
            valid_count_map: HxW uint8 number of valid candidates per pixel.
    """
    s5 = cfg["stage5_fusion"]
    tau = s5["weight_tau"]
    min_cand = s5["min_candidates"]
    patch_r = s5["patch_radius"]

    h, w = ref_frame.shape[:2]
    ref_f = ref_frame.astype(np.float32)

    protect_bool = protect_mask > 0

    # Pre-compute per-neighbor weight maps (vectorised)
    valid_masks = []      # list of HxW bool
    weight_maps = []      # list of HxW float32
    pixel_stacks = []     # list of HxWx3 float32 (aligned neighbor pixels)

    for reg, g_conf, alpha in zip(aligned_neighbors, green_confs, alphas):
        if not reg["valid"]:
            continue

        align_conf = reg["confidence"]                        # HxW float32
        ncc_map = _compute_ncc_map(ref_frame, reg["aligned"], patch_r, protect_bool)

        W = (
            align_conf
            * (1.0 - g_conf)
            * (1.0 - alpha)
            * np.maximum(ncc_map, 0.0)
        ).astype(np.float32)

        valid = W > tau
        valid_masks.append(valid)
        weight_maps.append(W)
        pixel_stacks.append(reg["aligned"].astype(np.float32))

    n_valid = len(valid_masks)

    # Per-pixel valid candidate count
    if n_valid == 0:
        valid_count = np.zeros((h, w), dtype=np.uint8)
    else:
        valid_count = sum(v.astype(np.uint8) for v in valid_masks).astype(np.uint8)

    # Pixels with enough candidates get weighted median; rest fall back to ref
    enough = valid_count >= min_cand

    fused = ref_f.copy()

    if n_valid > 0:
        # Stack all neighbour pixels and weights: shape (N, H, W, 3) and (N, H, W)
        pix_arr = np.stack(pixel_stacks, axis=0)         # NxHxWx3
        wgt_arr = np.stack(weight_maps, axis=0)          # NxHxW
        val_arr = np.stack(valid_masks, axis=0)          # NxHxW bool

        # Fuse where we have enough candidates
        fused_region = _weighted_median_vectorised(pix_arr, wgt_arr, val_arr)
        fused[enough] = fused_region[enough]

    fused = np.clip(fused, 0, 255).astype(np.uint8)

    # Restore protected pixels unconditionally
    fused[protect_bool] = ref_frame[protect_bool]

    # Residual mask: not enough candidates AND not protected
    residual_mask = np.zeros((h, w), dtype=np.uint8)
    residual_mask[~enough & ~protect_bool] = 255

    # Average weight map for debug
    if weight_maps:
        avg_weight = np.mean(weight_maps, axis=0).astype(np.float32)
    else:
        avg_weight = np.zeros((h, w), np.float32)

    return {
        "fused": fused,
        "residual_mask": residual_mask,
        "weight_map": avg_weight,
        "valid_count_map": valid_count,
    }


def _compute_ncc_map(
    ref: np.ndarray,
    aligned: np.ndarray,
    patch_r: int,
    protect_bool: np.ndarray,
) -> np.ndarray:
    """Patch-level NCC between ref and aligned frame.

    Returns HxW float32 in [-1, 1].
    Uses a box-filter approximation for speed.
    """
    ref_g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    aln_g = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Zero-out protected pixels so tubes don't dominate the correlation
    ref_g_m = ref_g.copy()
    aln_g_m = aln_g.copy()
    ref_g_m[protect_bool] = 0.0
    aln_g_m[protect_bool] = 0.0

    ksize = 2 * patch_r + 1
    def box(x: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(x, -1, (ksize, ksize), normalize=True)

    mu_r = box(ref_g_m)
    mu_a = box(aln_g_m)
    mu_rr = box(ref_g_m * ref_g_m)
    mu_aa = box(aln_g_m * aln_g_m)
    mu_ra = box(ref_g_m * aln_g_m)

    cov = mu_ra - mu_r * mu_a
    std_r = np.sqrt(np.maximum(mu_rr - mu_r ** 2, 0))
    std_a = np.sqrt(np.maximum(mu_aa - mu_a ** 2, 0))

    denom = std_r * std_a
    ncc = np.where(denom > 1e-6, cov / denom, 0.0)
    return np.clip(ncc, -1.0, 1.0).astype(np.float32)


def _weighted_median_vectorised(
    pix_arr: np.ndarray,   # NxHxWx3
    wgt_arr: np.ndarray,   # NxHxW
    val_arr: np.ndarray,   # NxHxW bool
) -> np.ndarray:
    """Compute weighted median per pixel per channel.

    Returns HxWx3 float32.
    """
    N, H, W, C = pix_arr.shape
    result = np.zeros((H, W, C), dtype=np.float32)

    # Zero-out invalid candidates
    w_masked = wgt_arr * val_arr.astype(np.float32)  # NxHxW

    # Sort by pixel intensity per channel and find weighted 0.5 quantile
    for c in range(C):
        vals = pix_arr[:, :, :, c]   # NxHxW
        w = w_masked                  # NxHxW

        # Sort along N axis
        sort_idx = np.argsort(vals, axis=0)
        sorted_vals = np.take_along_axis(vals, sort_idx, axis=0)
        sorted_w = np.take_along_axis(w, sort_idx, axis=0)

        # Cumulative weight, normalised
        cumw = np.cumsum(sorted_w, axis=0)
        total_w = cumw[-1:, :, :]
        safe_total = np.where(total_w > 0, total_w, 1.0)
        cumw_norm = cumw / safe_total

        # For each pixel, find first index where cumulative weight >= 0.5
        # Use argmax which returns the first True along axis 0
        idx = np.argmax(cumw_norm >= 0.5, axis=0)  # HxW
        result[:, :, c] = sorted_vals[idx, np.arange(H)[:, None], np.arange(W)[None, :]]

    return result


def save_fusion_debug(
    ref_frame: np.ndarray,
    fused: np.ndarray,
    weight_map: np.ndarray,
    valid_count_map: np.ndarray,
    residual_mask: np.ndarray,
    output_path: str,
    downsample: int = 1,
) -> None:
    """Save 5-panel debug: ref | fused | weight heatmap | valid count | residual."""
    weight_vis = apply_heatmap_overlay(ref_frame, weight_map, alpha=0.7)
    max_count = max(int(valid_count_map.max()), 1)
    count_norm = (valid_count_map.astype(np.float32) / max_count)
    count_vis = apply_heatmap_overlay(ref_frame, count_norm, alpha=0.7)
    residual_vis = (residual_mask > 0).astype(np.uint8) * 255
    panel = make_panel(
        [ref_frame, fused, weight_vis, count_vis, residual_vis],
        ["Reference", "Fused", "Avg weight", f"Valid count (max={max_count})", "Residual"],
        target_height=360,
    )
    save_debug(panel, output_path, downsample=downsample)
