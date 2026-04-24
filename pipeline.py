"""Scaffold green net removal pipeline — CLI entry point.

Usage:
    # Single image (fast dev iteration)
    python pipeline.py --mode image --input examples/downloaded-image.jpg

    # Video (dev speed: 1 frame/sec sample rate)
    python pipeline.py --mode video --frame-sample-rate 30

    # Video (full quality)
    python pipeline.py --mode video --frame-sample-rate 1
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from scaffold_denet.config import load_config, setup_output_dirs, get_device
from scaffold_denet.stage1_registration import register_frames, warp_mask, save_registration_debug
from scaffold_denet.stage2_green_confidence import compute_green_confidence, get_trimap, save_green_conf_debug
from scaffold_denet.stage3_matting import compute_alpha_matte, warp_alpha, save_matting_debug
from scaffold_denet.stage4_scaffold_protect import (
    compute_protection_mask, merge_protection_masks, save_protect_debug,
    _detect_lines,
)
from scaffold_denet.stage5_fusion import fuse_temporal_window, save_fusion_debug
from scaffold_denet.stage6_inpaint import inpaint_residuals, decontaminate_net, save_inpaint_debug
from scaffold_denet.utils.io_utils import (
    extract_frames, load_frame, save_frame,
    get_temporal_windows, select_reference_frame, frames_to_video, get_video_info,
)
from scaffold_denet.utils.viz_utils import make_final_compare_panel, save_debug


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Remove green scaffolding nets from images/videos."
    )
    p.add_argument("--config", default="config.yaml", help="Path to YAML config file.")
    p.add_argument("--mode", choices=("image", "video"), help="Override processing.mode.")
    p.add_argument("--input", help="Input image or video path (overrides config io.input_*).")
    p.add_argument("--output-dir", help="Override io.output_dir.")
    p.add_argument("--frame-sample-rate", type=int, help="Override processing.frame_sample_rate.")
    p.add_argument("--temporal-window", type=int, help="Override processing.temporal_window.")
    p.add_argument("--output-fps", type=float, help="Override io.output_fps.")
    p.add_argument("--no-gpu", action="store_true", help="Disable GPU even if available.")
    return p


def main() -> None:
    args = build_argparser().parse_args()

    overrides: dict = {}
    if args.mode:
        overrides.setdefault("processing", {})["mode"] = args.mode
    if args.frame_sample_rate:
        overrides.setdefault("processing", {})["frame_sample_rate"] = args.frame_sample_rate
    if args.temporal_window:
        overrides.setdefault("processing", {})["temporal_window"] = args.temporal_window
    if args.output_fps:
        overrides.setdefault("io", {})["output_fps"] = args.output_fps
    if args.output_dir:
        overrides.setdefault("io", {})["output_dir"] = args.output_dir
    if args.no_gpu:
        overrides.setdefault("processing", {})["gpu"] = False

    cfg = load_config(args.config, overrides)
    setup_output_dirs(cfg)
    device = get_device(cfg)
    print(f"[pipeline] device={device}  mode={cfg['processing']['mode']}")

    if cfg["processing"]["mode"] == "image":
        input_path = args.input or (cfg["io"].get("input_images") or [None])[0]
        if not input_path:
            print("ERROR: --input required for image mode", file=sys.stderr)
            sys.exit(1)
        run_image_pipeline(cfg, input_path, device)
    else:
        input_path = args.input or cfg["io"]["input_video"]
        run_video_pipeline(cfg, input_path, device)


def run_image_pipeline(cfg: dict, image_path: str, device: str) -> None:
    """Single-image mode: S2 → S3 → S4 → S6 (no temporal fusion)."""
    print(f"[pipeline] Image mode: {image_path}")
    frame = load_frame(image_path)
    dbg = cfg["debug"]
    ds = dbg["downsample_debug"]
    debug_dir = cfg["io"]["debug_dir"]

    # Stage 2 — green confidence + trimap
    from scaffold_denet.utils.color_utils import compute_hsv_green_mask, compute_exg_mask
    s2 = cfg["stage2_green_confidence"]
    hsv_conf = compute_hsv_green_mask(frame, s2["hsv_lower"], s2["hsv_upper"], s2["blur_kernel"])
    exg_conf = compute_exg_mask(frame)
    green_conf, trimap = get_trimap(frame, cfg)

    if dbg["save_green_conf"]:
        save_green_conf_debug(
            frame, hsv_conf, exg_conf, green_conf, trimap,
            os.path.join(debug_dir, "green_conf", "image_green.png"), ds,
        )

    # Stage 3 — alpha matting
    matting = compute_alpha_matte(frame, trimap, cfg)
    alpha = matting["alpha"]
    if dbg["save_alpha"]:
        save_matting_debug(
            frame, trimap, alpha, matting["foreground"],
            os.path.join(debug_dir, "green_conf", "image_alpha.png"), ds,
        )

    # Stage 4 — scaffold protection
    protect_mask = compute_protection_mask(frame, cfg)
    s4 = cfg["stage4_scaffold_protect"]
    gray_clahe = _apply_clahe(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), s4)
    lines = _detect_lines(gray_clahe, s4)
    if dbg["save_protect_mask"]:
        save_protect_debug(
            frame, lines, protect_mask,
            os.path.join(debug_dir, "protect_mask", "image_protect.png"), ds,
        )

    # Stage 6 — net removal via saturation suppression.
    # decontaminate_net desaturates net-green pixels scaled by alpha, converting
    # green net → gray while preserving structure visible through mesh holes.
    # Inpainting is intentionally skipped: cv2.inpaint on large fiber masks
    # propagates surrounding semi-transparent green inward and makes results worse.
    decontam = frame
    for _ in range(2):
        decontam, _ = decontaminate_net(decontam, alpha, protect_mask, cfg, green_conf=green_conf)
    inpainted = decontam
    start_frame = decontam  # for compare panel

    # Save output
    stem = Path(image_path).stem
    out_path = os.path.join(cfg["io"]["frames_out_dir"], f"{stem}_result.png")
    save_frame(inpainted, out_path)
    print(f"[pipeline] Saved result: {out_path}")

    if dbg["save_compare_panel"]:
        compare = make_final_compare_panel(
            frame, green_conf, protect_mask, start_frame, inpainted, target_height=400
        )
        compare_path = os.path.join(debug_dir, "compare", f"{stem}_compare.png")
        save_debug(compare, compare_path, downsample=1)
        print(f"[pipeline] Saved compare panel: {compare_path}")


def _apply_clahe(gray: np.ndarray, s4: dict) -> np.ndarray:
    clahe = cv2.createCLAHE(
        clipLimit=s4["clahe_clip_limit"],
        tileGridSize=(s4["clahe_tile_size"], s4["clahe_tile_size"]),
    )
    return clahe.apply(gray)


def run_video_pipeline(cfg: dict, video_path: str, device: str) -> None:
    """Full video pipeline: extract → window → S1-S6 per window → encode."""
    proc = cfg["processing"]
    io = cfg["io"]
    dbg = cfg["debug"]
    ds = dbg["downsample_debug"]

    print(f"[pipeline] Video mode: {video_path}")
    info = get_video_info(video_path)
    print(f"[pipeline] Video: {info['width']}x{info['height']} @ {info['fps']:.1f}fps  "
          f"({info['n_frames']} frames)")

    # 1. Extract frames
    sample_rate = proc["frame_sample_rate"]
    frames_in_dir = io["frames_in_dir"]
    print(f"[pipeline] Extracting frames (sample_rate={sample_rate})...")
    frame_paths = extract_frames(video_path, frames_in_dir, sample_rate=sample_rate)
    print(f"[pipeline] Extracted {len(frame_paths)} frames.")

    if not frame_paths:
        print("ERROR: No frames extracted.", file=sys.stderr)
        sys.exit(1)

    # 2. Build temporal windows
    win_size = proc["temporal_window"]
    windows = get_temporal_windows(frame_paths, window_size=win_size, stride=1)
    print(f"[pipeline] Processing {len(windows)} windows (window_size={win_size})...")

    frames_out_dir = io["frames_out_dir"]
    debug_dir = io["debug_dir"]

    for win in tqdm(windows, desc="Processing windows"):
        ref_idx = win["ref_idx"]
        ref_path = win["ref_path"]
        nbr_paths = win["neighbor_paths"]

        frame_name = f"frame_{ref_idx:06d}"
        ref_frame = load_frame(ref_path)
        neighbor_frames = [load_frame(p) for p in nbr_paths]

        # Stage 2 — green confidence for ref + all neighbors
        green_conf_ref, trimap = get_trimap(ref_frame, cfg)
        green_confs_nbr = [compute_green_confidence(n, cfg) for n in neighbor_frames]

        # Stage 3 — alpha matte for ref only
        matting = compute_alpha_matte(ref_frame, trimap, cfg)
        alpha_ref = matting["alpha"]

        # Stage 1 — register neighbors to ref
        aligned_results = register_frames(ref_frame, neighbor_frames, cfg, device=device)

        # Approximate neighbor alphas by warping ref alpha
        alphas_nbr = []
        for res in aligned_results:
            if res["valid"] and res["homography"] is not None:
                try:
                    H_inv = np.linalg.inv(res["homography"])
                    a = warp_alpha(alpha_ref, H_inv, ref_frame.shape[:2])
                except np.linalg.LinAlgError:
                    a = alpha_ref.copy()
            else:
                a = alpha_ref.copy()
            alphas_nbr.append(a)

        # Stage 4 — scaffold protection (union across window)
        protect_ref = compute_protection_mask(ref_frame, cfg)
        if cfg["stage4_scaffold_protect"]["temporal_protect_union"]:
            protect_masks = [protect_ref]
            for res in aligned_results:
                if res["valid"]:
                    p = compute_protection_mask(res["aligned"], cfg)
                    protect_masks.append(p)
            protect_mask = merge_protection_masks(protect_masks)
        else:
            protect_mask = protect_ref

        # Stage 5 — temporal median fusion
        fusion_out = fuse_temporal_window(
            ref_frame, aligned_results, green_confs_nbr, alphas_nbr, protect_mask, cfg
        )

        # Stage 6 — residual inpainting
        # Do NOT pass background_estimate: PyMatting's estimate is blurry for dense net
        # regions and destroys scaffold structure. Let cv2.inpaint propagate from the
        # surrounding pixels (scaffold, sky, ground) into residual holes instead.
        inpainted = inpaint_residuals(
            fusion_out["fused"], fusion_out["residual_mask"], protect_mask, cfg,
            frame_idx=ref_idx,
        )

        # Two passes of HSV saturation suppression: the first pass's output still
        # carries residual green tint in some areas (fused pixel values change hue/sat
        # relative to original, needing a second suppression cycle to reach <1% green).
        for _ in range(2):
            inpainted, _ = decontaminate_net(
                inpainted, alpha_ref, protect_mask, cfg, green_conf=green_conf_ref
            )

        # Save output frame
        out_frame_path = os.path.join(frames_out_dir, f"frame_{ref_idx:06d}.png")
        save_frame(inpainted, out_frame_path)

        # Save debug panels
        if dbg["save_green_conf"] and ref_idx % 30 == 0:
            from scaffold_denet.utils.color_utils import compute_hsv_green_mask, compute_exg_mask
            s2 = cfg["stage2_green_confidence"]
            save_green_conf_debug(
                ref_frame,
                compute_hsv_green_mask(ref_frame, s2["hsv_lower"], s2["hsv_upper"], s2["blur_kernel"]),
                compute_exg_mask(ref_frame),
                green_conf_ref, trimap,
                os.path.join(debug_dir, "green_conf", f"{frame_name}_green.png"), ds,
            )
        if dbg["save_protect_mask"] and ref_idx % 30 == 0:
            s4 = cfg["stage4_scaffold_protect"]
            gray_clahe = _apply_clahe(cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY), s4)
            lines = _detect_lines(gray_clahe, s4)
            save_protect_debug(
                ref_frame, lines, protect_mask,
                os.path.join(debug_dir, "protect_mask", f"{frame_name}_protect.png"), ds,
            )
        if dbg["save_fusion_weights"] and ref_idx % 30 == 0:
            save_fusion_debug(
                ref_frame, fusion_out["fused"], fusion_out["weight_map"],
                fusion_out["valid_count_map"], fusion_out["residual_mask"],
                os.path.join(debug_dir, "fusion_weights", f"{frame_name}_weights.png"), ds,
            )
        if dbg["save_compare_panel"] and ref_idx % 10 == 0:
            compare = make_final_compare_panel(
                ref_frame, green_conf_ref, protect_mask,
                fusion_out["fused"], inpainted, target_height=360,
            )
            save_debug(
                compare,
                os.path.join(debug_dir, "compare", f"{frame_name}_compare.png"),
                downsample=1,
            )

    # Encode output videos
    output_fps = io["output_fps"]
    video_out_dir = io["video_out_dir"]
    print(f"[pipeline] Encoding output video at {output_fps}fps...")
    frames_to_video(frames_out_dir, os.path.join(video_out_dir, "result.mp4"), fps=output_fps)
    print(f"[pipeline] Done → {os.path.join(video_out_dir, 'result.mp4')}")

    compare_dir = os.path.join(debug_dir, "compare")
    compare_frames = sorted(Path(compare_dir).glob("*.png"))
    if compare_frames:
        frames_to_video(
            compare_dir,
            os.path.join(video_out_dir, "final_compare.mp4"),
            fps=output_fps / 10,  # slow — 1 compare panel per second
            pattern="frame_%06d_compare.png",
        )


if __name__ == "__main__":
    main()
