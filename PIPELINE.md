# Scaffold Green Net Removal Pipeline

A 6-stage hybrid pipeline to remove green safety netting from construction scaffolding videos and images while fully preserving the underlying metal/bamboo tube structure.

---

## Problem Statement

Construction scaffolding sites in China are wrapped in bright green safety nets (安全网). These nets are semi-transparent mesh: light passes through the mesh holes, revealing the scaffolding and building behind. Removing them from video/images is difficult because:

- The net is **semi-transparent** — its alpha value varies from ~0.1 (mesh holes) to ~1.0 (opaque fiber strands)
- The net **covers** the structural elements (tubes, connectors) — over-aggressive removal destroys the scaffold
- At typical video frame rates (60 fps), adjacent frames show the **same net position** — temporal fusion only works when there is enough camera or net motion

---

## Architecture Overview

```
Input Video/Image
 → [S1] Frame Registration        (ORB → LoFTR fallback)
 → [S2] Green Net Confidence      (HSV + ExG → trimap)
 → [S3] Alpha Matting             (PyMatting KNN, downsampled)
 → [S4] Scaffold Protection Mask  (LSD → HoughLinesP fallback)
 → [S5] Temporal Median Fusion    (cross-frame weighted median)  ← video only
 → [S6] Residual Inpainting       (cv2.inpaint, size-limited)
 → [S6] Saturation Suppression ×2 (HSV decontamination, 2 passes)
 → Output frames + result.mp4
```

Image mode skips S1 and S5 and goes directly S2 → S3 → S4 → S6 (suppression only).

---

## Stage-by-Stage Details

### Stage 1 — Frame Registration (`stage1_registration.py`)

Aligns each neighbor frame in the temporal window to the reference frame so that per-pixel comparisons are meaningful.

- **ORB matcher**: `cv2.ORB_create(nfeatures=3000)`, BFMatcher Hamming, Lowe ratio test 0.75
- **RANSAC homography**: `cv2.findHomography(..., cv2.RANSAC, reproj_threshold=3.0)`, check inlier_ratio ≥ 0.25
- **LoFTR fallback**: when ORB inlier_ratio < 0.25, falls back to `kornia.feature.LoFTR(pretrained="outdoor")` with confidence threshold 0.5
- Returns per-neighbor: `{aligned, confidence, homography, inlier_ratio, valid}`
- Alignment confidence approximated as `exp(-mean_abs_diff / 30)` in non-green regions

Key config:
```yaml
stage1_registration:
  method: "auto"           # orb → loftr fallback
  orb_nfeatures: 3000
  orb_ratio_test: 0.75
  ransac_reproj_threshold: 3.0
  inlier_ratio_threshold: 0.25
  loftr_conf_threshold: 0.5
```

---

### Stage 2 — Green Net Confidence (`stage2_green_confidence.py`)

Produces a per-pixel confidence map `[0,1]` of "how likely this pixel belongs to the net", and a trimap for PyMatting.

- **HSV soft mask**: blur → `cv2.cvtColor` → normalize S channel in green hue band H∈[35,85], S∈[40,255]
- **ExG index**: `(2·G − R − B)` normalized, threshold at 0.05 (Excess Green, robust under shadows)
- **Combination**: `conf = 0.6·hsv + 0.4·exg`, morphological close(7) then open(3) to fill mesh gaps and remove noise
- **Trimap generation**:
  - `conf > fg_thresh (0.55)` eroded → definite FG (255 = net)
  - `conf > bg_thresh (0.2)` dilated → unknown band (128)
  - rest → definite BG (0)

Key config:
```yaml
stage2_green_confidence:
  hsv_lower: [35, 40, 40]
  hsv_upper: [85, 255, 255]
  exg_threshold: 0.05
  hsv_weight: 0.6
  exg_weight: 0.4
  blur_kernel: 5
  morph_close_kernel: 7
  morph_open_kernel: 3
  trimap_fg_threshold: 0.55
  trimap_bg_threshold: 0.2
  trimap_erode_px: 5
  trimap_dilate_px: 15
```

---

### Stage 3 — Alpha Matting (`stage3_matting.py`)

Estimates per-pixel net opacity α ∈ [0,1] from the trimap using PyMatting KNN matting.

- Input: BGR frame → RGB float32, trimap 0/128/255 → 0.0/0.5/1.0
- **Downsampling for speed**: frame is resized so longest side ≤ `matting_max_size` (640px default) before calling PyMatting. Alpha is upsampled back with bilinear interpolation. This gives ~10× speedup (70 min → 8 min for 140 frames on a 1920×1080 video) with minimal quality loss for a broad confidence map.
- Output: `alpha` clipped to `[alpha_clip_low, alpha_clip_high]` = [0.02, 0.98]
- Foreground/background estimates optionally computed via `estimate_foreground_ml` — **not used** for filling (PyMatting background estimate is too blurry for dense net regions and destroys scaffold structure)
- Neighbor alphas are approximated cheaply by warping `alpha_ref` via the inverse homography — no per-frame matting

Key config:
```yaml
stage3_matting:
  method: "knn"
  alpha_clip_low: 0.02
  alpha_clip_high: 0.98
  foreground_estimate: true
  matting_max_size: 640    # 0 = no resize (slow)
```

---

### Stage 4 — Scaffold Protection Mask (`stage4_scaffold_protect.py`)

Detects the scaffold structural lines (tubes, poles, connectors) and creates a binary mask over them. These pixels are **protected** from being aggressively processed — only light desaturation is applied.

- **CLAHE pre-processing**: `clipLimit=2.0, tileGridSize=(8,8)` to enhance tube contrast behind the net
- **LSD** (Line Segment Detector): `cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)`, filter by:
  - `min_length ≥ 80px` (eliminates short net fiber lines)
  - angle within ±15° of allowed angles: {0°, 45°, 90°, 135°} (scaffold geometry angles)
- **Hough fallback**: `cv2.HoughLinesP` when LSD returns fewer than 5 lines
- Lines drawn at `line_thickness=5`, then dilated with ellipse kernel (5×5, 1 iteration)
- **Temporal union** (video mode): protection masks from all valid aligned neighbor frames are OR-merged → robustly covers partially-obscured tubes

Key config:
```yaml
stage4_scaffold_protect:
  method: "lsd_hough"
  lsd_min_length: 80
  lsd_angle_tolerance: 15
  lsd_allowed_angles: [0, 45, 90, 135]
  line_thickness: 5
  dilate_kernel: 5
  dilate_iterations: 1
  temporal_protect_union: true
```

---

### Stage 5 — Temporal Median Fusion (`stage5_fusion.py`)  *(video only)*

Exploits multiple frames to find "clean background" pixels seen through the mesh holes in neighbor frames, and fuses them as a weighted median into the reference frame.

**Per-pixel weight map** for each candidate frame t:

```
W_t = align_conf_t × (1 − green_conf_t) × (1 − alpha_t) × max(NCC_t, 0)
```

- `align_conf_t`: registration quality (1.0 = perfect alignment)
- `(1 − green_conf_t)`: prefer pixels with no net in the neighbor frame
- `(1 − alpha_t)`: prefer pixels with low net opacity in the ref frame (visible through mesh holes)
- `NCC_t`: normalized cross-correlation patch score (patch_radius=3) — suppresses ghosting

Weights below `weight_tau=0.1` are zeroed. Pixels with `valid_count < min_candidates=1` are marked as **residual** (temporal fusion couldn't help them).

Protected pixels (`protect_mask=255`) are always copied directly from the reference frame.

Key config:
```yaml
stage5_fusion:
  weight_tau: 0.1
  min_candidates: 1
  patch_radius: 3
  ncc_ignore_protected: true
  ncc_floor: 0.0
```

---

### Stage 6 — Inpainting + Saturation Suppression (`stage6_inpaint.py`)

Two sub-steps, applied sequentially:

#### 6a. Residual Inpainting (cv2.inpaint)

Fills small structural holes that temporal fusion couldn't restore.

- Filter `residual_mask`: remove protect_mask pixels, remove blobs < `lama_min_hole_area=50` px (too small to matter) and > `cv2_max_hole_area=5000` px (too large — cv2 smears gray blobs over large areas)
- **Critical design decision**: `cv2_max_hole_area` prevents the inpainter from being asked to fill large areas where no clean reference is available. Those large areas are handled by saturation suppression instead.
- Inpaint with `cv2.INPAINT_TELEA`, radius=15

Key config:
```yaml
stage6_inpaint:
  method: "cv2"
  cv2_inpaint_radius: 15
  cv2_max_hole_area: 5000
  lama_min_hole_area: 50
```

#### 6b. HSV Saturation Suppression (decontaminate_net) — 2 passes

The primary green removal mechanism. Applied **twice** to reach <1% residual green.

**Principle**: For each confirmed net-green pixel, reduce the HSV saturation channel. This converts green net → gray without requiring any knowledge of the background color. It is mathematically stable at all alpha values (no division by 1−α, unlike alpha compositing inversion).

**Net pixel detection**:
```python
net_green = (H ∈ [35,85]) & (S > sat_thresh=40)
```
`sat_thresh=40` is intentionally low to catch all net pixels including diffuse-light-mixed areas. The value matches stage2's lower saturation bound.

**Suppression factor** per pixel:
```python
suppress_factor = max(alpha, green_conf)   # element-wise
suppress = net_green × max(suppress_factor, min_suppress)
S_out = S_in × (1 − suppress)
```

`min_suppress=0.85` ensures even weakly-detected net pixels lose at least 85% saturation (max `S_out = 255×0.15 = 38`, below any visible green threshold).

**Protected tube pixels** (protect_mask):
- Pure tube pixels (not net_green): restored from original — full structural detail preserved
- Tube pixels that are also net_green: lighter desaturation at `protect_suppress=0.6` — keeps tube geometry, reduces green tint
  ```python
  S_out = S_in × (1 − 0.6) = 0.4 × S_in
  ```

**Why 2 passes?**: After the fused frame passes through cv2.inpaint, some pixels shift in hue/saturation. A single suppression pass brings green from ~30% to ~5%. A second pass on the already-suppressed output gets it to <1%.

Key config:
```yaml
stage6_inpaint:
  decontam_alpha_hi: 0.75
  decontam_sat_thresh: 40
  decontam_min_suppress: 0.85
  decontam_protect_suppress: 0.6
```

---

## Pipeline Modes

### Image mode (`--mode image`)

```
load frame
  → S2 (green confidence + trimap)
  → S3 (alpha matting, full resolution or downsampled)
  → S4 (scaffold protection mask)
  → S6b ×2 (saturation suppression, 2 passes)
  → save result
```

No registration or temporal fusion. Suitable for single-image batch processing.

### Video mode (`--mode video`)

```
extract frames (every Nth, N=frame_sample_rate)
for each temporal window (size=temporal_window, stride=1):
  → S2 for ref + all neighbors
  → S3 for ref only (neighbors get warped alpha)
  → S1 register all neighbors to ref
  → S4 (temporal-union protection mask)
  → S5 weighted temporal median fusion
  → S6a residual inpainting (size-limited)
  → S6b ×2 saturation suppression
  → save frame
encode output video (libx264, crf=18)
```

---

## Performance

| Setting | Value |
|---|---|
| Input video | 1920×1080 @ 60fps, 144s |
| Frame sample rate (dev) | 60 (≈1fps) |
| Frames processed | 140 |
| Wall time (dev, CPU) | ~8 minutes |
| Matting resolution | 640×360 (downsampled 3×) |
| Output video | 30fps MP4, ~37MB |

**Speedup from `matting_max_size=640`**: ~10× (was 70 min → 8 min for 140 frames).

---

## Results

| Metric | Single Image | Video (avg) |
|---|---|---|
| Input green coverage | 71.9% | 20–49% |
| Output green coverage | **0.6%** | **~1%** |
| Green reduction | **99.2%** | **97%+** |
| Scaffold structure | Fully preserved | Fully preserved |
| Gray blob artifacts | None | None |

---

## Design Decisions & Lessons Learned

**Why saturation suppression instead of alpha compositing inversion?**  
The compositing inversion `B = (P − α·F) / (1−α)` amplifies noise by `1/(1−α)`. At α=0.75 this is 4× amplification — any small pixel error becomes a large pink/teal/black artifact. Saturation suppression `S_out = S_in × (1 − suppress)` is always bounded and stable.

**Why NOT use PyMatting's background estimate for fill?**  
PyMatting's `estimate_foreground_ml` produces a blurry smeared background estimate in dense net regions. Using it to pre-fill residual holes destroys scaffold structural detail — visible as blurry gray patches with no tube geometry. The background estimate is computed but **never used** for filling.

**Why cap cv2.inpaint hole size?**  
`cv2.inpaint` works by propagating surrounding pixel values inward. For small holes (<5000px) this works well. For large holes (the net covering a building face), it fills the entire area with a uniform smear of the surrounding colors — gray blobs. The 5000px cap routes large areas to the saturation suppressor instead.

**Why 2 passes of saturation suppression?**  
After temporal fusion, some pixels have HSV values that differ from the original frame (values from aligned neighbor frames, inpainted values). A single pass reduces green ~30% → 5%. The second pass operates on the already-suppressed output and pushes remaining green 5% → <1%.

**Why `sat_thresh=40` instead of the original 100?**  
With `sat_thresh=100`, only 27.9% of green net pixels were caught (many net pixels have S=40–100 due to diffuse lighting and semi-transparent mixing). Lowering to 40 catches all net pixels (consistent with stage2's HSV lower bound). The min_suppress floor prevents over-suppression of genuinely low-saturation areas.

---

## Configuration Reference

```yaml
io:
  input_video: "examples/video_20260415_170737.mp4"
  output_fps: 30

processing:
  mode: "video"                 # "video" | "image"
  temporal_window: 9            # neighbor frames per fusion window
  temporal_stride: 1
  frame_sample_rate: 30         # 30 for dev (1fps), 1 for full quality

stage3_matting:
  method: "knn"
  matting_max_size: 640         # 0 = no resize; 640 = ~10× speedup

stage4_scaffold_protect:
  lsd_min_length: 80            # ignore short net-fiber lines
  lsd_allowed_angles: [0, 45, 90, 135]
  temporal_protect_union: true

stage5_fusion:
  weight_tau: 0.1
  min_candidates: 1
  patch_radius: 3

stage6_inpaint:
  method: "cv2"
  cv2_inpaint_radius: 15
  cv2_max_hole_area: 5000       # prevent gray-blob artifacts
  decontam_sat_thresh: 40       # catch all net pixels (matches stage2 lower S bound)
  decontam_min_suppress: 0.85   # max S_out = 38 (near-gray)
  decontam_protect_suppress: 0.6 # lighter touch for tube pixels
```

---

## Running

```bash
# Single image (fast, no GPU needed)
python pipeline.py --mode image --input examples/downloaded-image.jpg

# Video dev run (1fps sample, ~8 min on CPU)
python pipeline.py --mode video --frame-sample-rate 60 --temporal-window 5

# Video full quality (every frame, slow)
python pipeline.py --mode video --frame-sample-rate 1 --temporal-window 9

# Post-process output frames (optional cleanup pass)
python postprocess_degreen.py --frames-dir outputs/frames_out --min-blob-area 2000
```

Output locations:
- `outputs/frames_out/` — processed PNG frames
- `outputs/video_out/result.mp4` — encoded output video
- `outputs/debug/compare/` — side-by-side comparison panels
- `outputs/debug/fusion_weights/` — weight maps, valid count, residual masks
