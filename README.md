# Scaffold Green Net Removal

A 6-stage pipeline to remove green safety nets (安全网) from construction scaffolding videos and images while preserving the underlying scaffold structure.

![Compare panel example](outputs/specific_frames_out/frame_003300_compare.png)

---

## Problem

Chinese construction sites wrap scaffolding in bright green safety nets. The nets are semi-transparent mesh — fiber strands are nearly opaque while mesh holes let light through, revealing the scaffold behind. Naive removal destroys the structure; this pipeline handles the semi-transparency and protects scaffold tubes explicitly.

---

## Pipeline

```
Input Video/Image
 → [S1] Frame Registration        (ORB → LoFTR fallback)
 → [S2] Green Confidence Map      (HSV + ExG fusion → trimap)
 → [S3] Alpha Matting             (PyMatting KNN)
 → [S4] Scaffold Protection Mask  (LSD → HoughLinesP fallback)
 → [S5] Temporal Median Fusion    (weighted cross-frame median) ← video only
 → [S6] Residual Inpainting       (cv2.inpaint, size-limited)
       + Saturation Suppression ×2 (HSV decontamination)
 → Output frames / result.mp4
```

Image mode skips S1 and S5: S2 → S3 → S4 → S6.

---

## Sample Results (frames 900, 2100, 3300, 4500, 5700, 6900)

Results are in [`outputs/specific_frames_out/`](outputs/specific_frames_out/). Each frame has:
- `frame_XXXXXX_result.png` — degreened output
- `frame_XXXXXX_compare.png` — side-by-side: original | green confidence | protect mask | fused | final

---

## Setup

```bash
# Create conda environment
conda create -n scaffold-denet python=3.10 -y
conda activate scaffold-denet

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install -r requirements.txt
```

Or run the full setup script:
```bash
bash setup_env.sh
```

---

## Usage

**Single image:**
```bash
python pipeline.py --mode image --input examples/downloaded-image.jpg
```

**Video (dev speed — 1 frame/sec sampling):**
```bash
python pipeline.py --mode video --frame-sample-rate 30
```

**Video (full quality):**
```bash
python pipeline.py --mode video --frame-sample-rate 1
```

**Specific frames (extract then process):**
```bash
ffmpeg -i examples/video.mp4 \
  -vf "select='eq(n\,900)+eq(n\,2100)'" -vsync 0 outputs/specific_frames/frame_%06d.png
python pipeline.py --mode image --input outputs/specific_frames/frame_000900.png
```

---

## Configuration

All parameters live in `config.yaml`:

| Section | Key settings |
|---------|-------------|
| `stage2_green_confidence` | HSV thresholds, ExG weight, trimap margins |
| `stage3_matting` | Method (`knn`/`cf`), max resolution |
| `stage4_scaffold_protect` | Line detection method, dilation size |
| `stage5_fusion` | Temporal window size, NCC patch radius |
| `stage6_inpaint` | Method (`cv2`/`lama`/`none`), hole size limits, saturation suppression strength |

---

## Optional Backends

| Backend | Purpose | Install |
|---------|---------|---------|
| LaMa | Large-hole inpainting | `git clone https://github.com/advimman/lama vendor/lama` |
| GCA-Matting | Higher-quality alpha | `git clone https://github.com/Yaoyi-Li/GCA-Matting` |
| E2FGVI | Temporal video inpainting (non-commercial) | `git clone https://github.com/MCG-NKU/E2FGVI` |

Enable in `config.yaml` under `stage6_inpaint` / `stage3_matting`.

---

## Output Structure

```
outputs/
  frames_in/          raw extracted frames
  frames_out/         degreened frames
  specific_frames_out/ results for spot-checked frames
  video_out/          result.mp4 + final_compare.mp4
  debug/
    green_conf/       green confidence + trimap visualizations
    protect_mask/     scaffold protection mask overlays
    fusion_weights/   temporal fusion weight maps
    compare/          side-by-side comparison panels
```

---

## Requirements

- Python 3.10+
- OpenCV 4.8+
- PyMatting 1.1+
- PyTorch 2.1+ (for LoFTR fallback)
- Kornia 0.7+
