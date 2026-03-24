# Copilot Instructions

## Project Overview
Python tool for pixel-level image comparison with a tkinter GUI that provides a
swipe-to-compare slider between actual and expected images. Mirrors Playwright's
`toHaveScreenshot` API (`maxDiffPixels` / `maxDiffRatio`).

## Tech Stack
- **Language**: Python 3.10+
- **Image diffing**: [`pixelmatch`](https://pypi.org/project/pixelmatch/) — Python port of the same algorithm Playwright uses (perceptual diff + anti-aliasing detection)
- **Image I/O**: `Pillow` (PIL fork)
- **Alignment / region detection**: `opencv-python-headless` + `numpy` (optional but recommended)
- **GUI**: `tkinter` (stdlib, no extra install) — Canvas-based swipe reveal

## Directory Structure
```
src/
  compare.py    # Core comparison logic — compare_images(), find_diff_regions()
  align.py      # Pre-alignment strategies (phase_correlation, auto_crop, ECC, ORB)
  viewer.py     # tkinter GUI — ComparisonViewer class + CLI entry point
example.py      # End-to-end demo: generates test images, compares, opens viewer
requirements.txt
```

## Developer Workflows
```bash
# Install dependencies
pip install -r requirements.txt

# Run the end-to-end demo
python example.py

# Compare two images via CLI (opens GUI)
python -m src.viewer actual.png expected.png

# Tolerant mode: allow up to 1% of pixels to differ
python -m src.viewer actual.png expected.png --max-diff-ratio 0.01

# Handle padding/margin differences with phase_correlation (FFT-based, fastest)
python -m src.viewer actual.png expected.png --align phase_correlation

# Handle padding/margin differences with auto-crop alignment
python -m src.viewer actual.png expected.png --align auto_crop

# Handle viewport/scroll offsets with ECC registration
python -m src.viewer actual.png expected.png --align ecc

# Save diff image without opening GUI
python -c "
from src.compare import compare_images
r = compare_images('actual.png', 'expected.png', output_diff='diff.png')
print(r.passed, r.diff_pixels, r.diff_regions)
"
```

## Key Concepts
- **expected / baseline**: reference image committed to source control.
- **actual / snapshot**: image produced by the current run (gitignored).
- **diff**: red-highlighted pixel difference image (gitignored).
- **threshold** (`0.0–1.0`): per-pixel colour-sensitivity for pixelmatch (lower = stricter).
- **max_diff_pixels / max_diff_ratio**: pass-fail gates; set to `-1` to disable either check.
- **DiffRegion**: bounding box `(x, y, width, height, center, pixel_count)` of a contiguous cluster of differing pixels, detected via OpenCV connected-component labeling on the diff image's red channel.

## Core API — `compare_images()` in `src/compare.py`
```python
from src.compare import compare_images

result = compare_images(
    actual="actual.png",
    expected="expected.png",
    max_diff_pixels=0,       # int, -1 to disable
    max_diff_ratio=0.0,      # float 0–1, -1.0 to disable
    threshold=0.1,           # pixelmatch per-pixel sensitivity
    output_diff="diff.png",  # optional; saves diff PNG
    align="phase_correlation",  # "none"|"phase_correlation"|"auto_crop"|"ecc"|"orb"
    max_shift=1,             # int; spatial acceptance range in pixels (0 = disabled)
    detect_regions=True,     # populate result.diff_regions
)
# result.passed, result.diff_pixels, result.diff_ratio, result.diff_image
# result.diff_regions → list of DiffRegion(x,y,width,height,center,pixel_count)
```
Both tolerances are checked; the result fails if **either** is exceeded.

### `max_shift` vs `align`
| | `max_shift=N` | `align=...` |
|---|---|---|
| Modifies images? | **No** — images untouched | Yes — warps actual |
| How it works | For each diff pixel, check if actual's colour appears in expected's ±N px neighbourhood; if yes, not counted | Detects translation and applies `warpAffine` before pixelmatch |
| Best for | Small known tolerances (1–5 px rounding differences) | Larger or unknown shifts |
| Diff image | Only shows pixels outside the tolerance window | Shows pixels after correction |

## Alignment Strategies — `src/align.py`
For same-size images where UI elements are at different internal positions (wrong padding, margin differences between templates):

| Strategy | When to use | Deps |
|---|---|---|
| `"none"` (default) | Images from identical template | — |
| `"phase_correlation"` | Global x/y content shift (best default for padding diffs) | OpenCV |
| `"auto_crop"` | Uniform whitespace/background surrounds content | Pillow only |
| `"ecc"` | Shift + rotation; more robust, slower than phase | OpenCV |
| `"orb"` | Perspective distortion, large positional shift | OpenCV |

`phase_correlation` uses `cv2.phaseCorrelate` (FFT cross-power spectrum) to detect the global x/y translation offset and warps actual onto expected in one step — no convergence needed. `auto_crop` strips uniform background colour from borders of both images, normalising where content starts. `ecc` uses `cv2.findTransformECC` (translation mode by default) and warps actual → expected coordinates.

## GUI — `ComparisonViewer` in `src/viewer.py`
- Drag or use `← →` keys to move the vertical divider (actual left / expected right).
- `D` toggles the diff overlay; `B` toggles bounding box annotations for each diff region.
- `R` resets divider to centre; `Q`/Escape quits.
- Status bar shows pass/fail, diff pixel count, diff percentage, and region count.

## Conventions
- Images are always converted to RGBA before comparison.
- Images must be the same size after any alignment; a `ValueError` is raised otherwise.
- `pixelmatch` ignores anti-aliased pixels by default (`include_aa=False`).
- `find_diff_regions()` detects bounding boxes by thresholding the red channel of the diff image (R − G > 80 and R − B > 80) then running `cv2.connectedComponentsWithStats`.
- The `--threshold` CLI flag maps to pixelmatch's per-pixel sensitivity (not a pass-fail gate).
- opencv is optional: region detection and ECC/ORB alignment silently degrade if it is not installed.
