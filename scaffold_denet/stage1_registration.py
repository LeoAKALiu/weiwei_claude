"""Stage 1: Frame registration — ORB homography with LoFTR fallback."""

import cv2
import numpy as np

from .utils.viz_utils import make_diff_heatmap, checkerboard_blend, make_panel, save_debug


def register_frames(
    ref_frame: np.ndarray,
    neighbor_frames: list[np.ndarray],
    cfg: dict,
    device: str = "cpu",
) -> list[dict]:
    """Align each neighbor frame to the reference frame.

    Returns a list of dicts (one per neighbor):
        aligned:       HxWx3 BGR uint8 warped neighbor
        confidence:    HxW float32 alignment quality [0,1]
        homography:    3x3 float64 or None if failed
        inlier_ratio:  fraction of RANSAC inliers
        method_used:   "orb" | "loftr" | "failed"
        valid:         True if alignment succeeded
    """
    s1 = cfg["stage1_registration"]
    ref_gray = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY)
    results = []
    for nbr in neighbor_frames:
        nbr_gray = cv2.cvtColor(nbr, cv2.COLOR_BGR2GRAY)
        result = _align_pair(ref_gray, nbr_gray, ref_frame, nbr, s1, device)
        results.append(result)
    return results


def _align_pair(
    ref_gray: np.ndarray,
    nbr_gray: np.ndarray,
    ref_frame: np.ndarray,
    nbr_frame: np.ndarray,
    s1: dict,
    device: str,
) -> dict:
    method = s1["method"]
    h, w = ref_gray.shape

    # ── ORB attempt ──────────────────────────────────────────────────────────
    if method in ("orb", "auto"):
        H, inlier_ratio = _register_orb(ref_gray, nbr_gray, s1)
        if H is not None and inlier_ratio >= s1["inlier_ratio_threshold"]:
            aligned = cv2.warpPerspective(nbr_frame, H, (w, h))
            conf = _alignment_confidence(ref_frame, aligned)
            return {
                "aligned": aligned, "confidence": conf,
                "homography": H, "inlier_ratio": inlier_ratio,
                "method_used": "orb", "valid": True,
            }

    # ── LoFTR fallback ───────────────────────────────────────────────────────
    if method in ("loftr", "auto"):
        H, inlier_ratio = _register_loftr(ref_gray, nbr_gray, s1, device)
        if H is not None and inlier_ratio >= s1["inlier_ratio_threshold"]:
            aligned = cv2.warpPerspective(nbr_frame, H, (w, h))
            conf = _alignment_confidence(ref_frame, aligned)
            return {
                "aligned": aligned, "confidence": conf,
                "homography": H, "inlier_ratio": inlier_ratio,
                "method_used": "loftr", "valid": True,
            }

    # ── Failed ───────────────────────────────────────────────────────────────
    return {
        "aligned": nbr_frame.copy(), "confidence": np.zeros((h, w), np.float32),
        "homography": None, "inlier_ratio": 0.0,
        "method_used": "failed", "valid": False,
    }


def _register_orb(
    ref_gray: np.ndarray,
    nbr_gray: np.ndarray,
    s1: dict,
) -> tuple[np.ndarray | None, float]:
    orb = cv2.ORB_create(nfeatures=s1["orb_nfeatures"])
    kp1, des1 = orb.detectAndCompute(ref_gray, None)
    kp2, des2 = orb.detectAndCompute(nbr_gray, None)

    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        return None, 0.0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw = matcher.knnMatch(des1, des2, k=2)
    good = [m for m, n in raw if m.distance < s1["orb_ratio_test"] * n.distance]

    if len(good) < s1["orb_min_good_matches"]:
        return None, 0.0

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, s1["ransac_reproj_threshold"])
    if H is None:
        return None, 0.0
    inlier_ratio = mask.ravel().sum() / max(len(mask), 1)
    return H, float(inlier_ratio)


def _register_loftr(
    ref_gray: np.ndarray,
    nbr_gray: np.ndarray,
    s1: dict,
    device: str,
) -> tuple[np.ndarray | None, float]:
    try:
        import torch
        import kornia.feature as KF
        import kornia as K
    except ImportError:
        return None, 0.0

    max_size = s1.get("loftr_max_size", 640)

    def _to_tensor(gray: np.ndarray) -> torch.Tensor:
        h, w = gray.shape
        scale = min(max_size / max(h, w), 1.0)
        if scale < 1.0:
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
        t = K.image_to_tensor(gray, False).float() / 255.0
        return t.unsqueeze(0).to(device), scale   # type: ignore

    t0, scale0 = _to_tensor(ref_gray)
    t1, scale1 = _to_tensor(nbr_gray)

    matcher = KF.LoFTR(pretrained=s1["loftr_pretrained"]).to(device).eval()
    with torch.no_grad():
        out = matcher({"image0": t0, "image1": t1})

    mkpts0 = out["keypoints0"].cpu().numpy() / scale0
    mkpts1 = out["keypoints1"].cpu().numpy() / scale1
    mconf = out["confidence"].cpu().numpy()

    keep = mconf > s1["loftr_conf_threshold"]
    mkpts0, mkpts1 = mkpts0[keep], mkpts1[keep]

    if len(mkpts0) < s1["loftr_min_matches"]:
        return None, 0.0

    H, mask = cv2.findHomography(
        mkpts1.reshape(-1, 1, 2),
        mkpts0.reshape(-1, 1, 2),
        cv2.RANSAC,
        s1["ransac_reproj_threshold"],
    )
    if H is None:
        return None, 0.0
    inlier_ratio = mask.ravel().sum() / max(len(mask), 1)
    return H, float(inlier_ratio)


def _alignment_confidence(ref_frame: np.ndarray, aligned: np.ndarray) -> np.ndarray:
    """Per-pixel confidence: exp(-|diff| / 30), smoothed over 15px blocks."""
    diff = cv2.absdiff(ref_frame, aligned).mean(axis=2).astype(np.float32)
    conf = np.exp(-diff / 30.0)
    # Smooth to avoid single-pixel noise dominating weights
    conf = cv2.blur(conf, (15, 15))
    return conf.astype(np.float32)


def warp_mask(mask: np.ndarray, H: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Warp a binary mask by a homography (used to approximate neighbor alpha maps)."""
    h, w = shape
    return cv2.warpPerspective(mask, H, (w, h), flags=cv2.INTER_LINEAR)


def save_registration_debug(
    ref_frame: np.ndarray,
    neighbor_frame: np.ndarray,
    aligned_frame: np.ndarray,
    result: dict,
    output_path: str,
    downsample: int = 1,
) -> None:
    """Save 4-panel debug: ref | neighbor | aligned | diff heatmap."""
    diff_vis = make_diff_heatmap(ref_frame, aligned_frame)
    method = result["method_used"]
    ir = result["inlier_ratio"]
    panel = make_panel(
        [ref_frame, neighbor_frame, aligned_frame, diff_vis],
        ["Reference", "Neighbor", f"Aligned ({method})", f"Diff (inlier={ir:.2f})"],
        target_height=360,
    )
    save_debug(panel, output_path, downsample=downsample)
