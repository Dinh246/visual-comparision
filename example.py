"""
End-to-end demo: generates test images, compares them, and opens the viewer.

Run from the project root:
    python example.py

The script creates PNG files in /tmp, runs compare_images(), prints
the result (including detected diff regions), and opens the GUI viewer.
"""

from pathlib import Path

from PIL import Image, ImageDraw
from src.compare import compare_images
from src.viewer import ComparisonViewer

# ── 1. Create a baseline "expected" image ───────────────────────────────────
# Objects are placed at their canonical positions.
expected_img = Image.new("RGB", (400, 300), color="#4c9be8")
draw = ImageDraw.Draw(expected_img)
draw.rectangle([50, 50, 350, 250], fill="#1e1e2e", outline="#cba6f7", width=4)  # card
draw.ellipse([150, 100, 250, 200], fill="#a6e3a1")                               # green circle
draw.rectangle([60, 60, 120, 90],  fill="#f38ba8")                               # pink badge
draw.text((130, 62), "Label", fill="white")                                      # text label

expected_path = Path("/tmp/expected.png")
expected_img.save(expected_path)

# ── 2. Create an "actual" image — every object shifted by +1 px in x and y ──
# This simulates a 1-pixel layout misalignment (e.g. rounding difference between
# a design template and a rendered component, or a 1 px margin change).
SHIFT = 1  # pixels; change to e.g. 5 or 20 to exaggerate the effect

actual_img = Image.new("RGB", (400, 300), color="#4c9be8")
adraw = ImageDraw.Draw(actual_img)
adraw.rectangle([50 + SHIFT, 50 + SHIFT, 350 + SHIFT, 250 + SHIFT],
                fill="#1e1e2e", outline="#cba6f7", width=4)
adraw.ellipse([150 + SHIFT, 100 + SHIFT, 250 + SHIFT, 200 + SHIFT], fill="#a6e3a1")
adraw.rectangle([60 + SHIFT, 60 + SHIFT, 120 + SHIFT, 90 + SHIFT], fill="#f38ba8")
adraw.text((130 + SHIFT, 62 + SHIFT), "Label", fill="white")

actual_path = Path("/tmp/actual.png")
actual_img.save(actual_path)

# ── 3. Compare (strict mode, region detection enabled) ──────────────────────
result = compare_images(
    actual=actual_path,
    expected=expected_path,
    max_diff_pixels=0,       # 0 = no tolerance (strict)
    max_diff_ratio=0.0,
    threshold=0.1,           # per-pixel colour sensitivity
    output_diff="/tmp/diff.png",
    detect_regions=True,
    region_dilate_px=4,
)

print(f"Status      : {'PASSED ✓' if result.passed else 'FAILED ✗'}")
print(f"Diff pixels : {result.diff_pixels:,} / {result.total_pixels:,}")
print(f"Diff ratio  : {result.diff_ratio:.6f}  ({result.diff_percentage:.4f} %)")
print(f"Diff image  : /tmp/diff.png")
print(f"Regions     : {len(result.diff_regions)}")
for i, region in enumerate(result.diff_regions, 1):
    cx, cy = region.center
    print(f"  #{i}  x={region.x} y={region.y}  "
          f"w={region.width} h={region.height}  "
          f"center=({cx},{cy})  pixels={region.pixel_count}")

# ── 4. Acceptance range demo: verify without correcting ─────────────────────
# The same actual (objects at x+1, y+1) is re-compared three ways so you can
# see the difference between strict mode, non-destructive tolerance, and warp.
print("\n── Acceptance range / alignment demo (objects at x+1, y+1) ────────")

# Strict — every off-by-one pixel is a failure
result_strict = compare_images(
    actual=actual_path,
    expected=expected_path,
    max_diff_pixels=-1,
    max_diff_ratio=-1.0,
    align="none",
    max_shift=0,
)
print(f"  strict (max_shift=0)  : diff_pixels={result_strict.diff_pixels}  "
      f"regions={len(result_strict.diff_regions)}")

# max_shift=1 acceptance range — diff pixels explainable by a 1px shift are
# not counted. Neither actual nor expected image is touched.
result_tolerant = compare_images(
    actual=actual_path,
    expected=expected_path,
    max_diff_pixels=0,
    max_diff_ratio=0.0,
    align="none",
    max_shift=SHIFT,   # accept positional differences up to SHIFT px
)
print(f"  max_shift={SHIFT} (no warp)   : diff_pixels={result_tolerant.diff_pixels}  "
      f"passed={result_tolerant.passed}")

# phase_correlation — detects and warps the shift away (corrects the image)
result_phase = compare_images(
    actual=actual_path,
    expected=expected_path,
    max_diff_pixels=0,
    max_diff_ratio=0.0,
    align="phase_correlation",
    max_shift=0,
)
print(f"  phase_correlation (warp): diff_pixels={result_phase.diff_pixels}  "
      f"passed={result_phase.passed}")

# ── 5. Text verification demo ────────────────────────────────────────────────
# create two simple white images with large, clearly readable text so Tesseract
# can OCR them reliably.  One pair matches (pass), the other has a typo (fail).
print("\n── Text verification demo (verify_text=True) ───────────────────────")

try:
    from PIL import ImageFont
    # Try to load a large font so Tesseract OCR is accurate
    _font = None
    for _fp in [
        "/System/Library/Fonts/Helvetica.ttc",           # macOS
        "/Library/Fonts/Arial.ttf",                      # macOS alt
        "C:/Windows/Fonts/arial.ttf",                    # Windows
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",  # Linux
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]:
        try:
            _font = ImageFont.truetype(_fp, 40)
            break
        except Exception:
            pass

    def _text_img(text: str) -> Image.Image:
        img = Image.new("RGB", (600, 120), color="white")
        ImageDraw.Draw(img).text((20, 30), text, fill="black", font=_font)
        return img

    txt_expected_img = _text_img("Hello, Visual Compare!")
    txt_matching_img = _text_img("Hello, Visual Compare!")   # identical
    txt_mismatch_img = _text_img("Hello, Visuel Compere!")   # two typos

    txt_expected_path = Path("/tmp/txt_expected.png")
    txt_matching_path = Path("/tmp/txt_matching.png")
    txt_mismatch_path = Path("/tmp/txt_mismatch.png")
    txt_expected_img.save(txt_expected_path)
    txt_matching_img.save(txt_matching_path)
    txt_mismatch_img.save(txt_mismatch_path)

    # Matching text → should pass
    r_match = compare_images(
        actual=txt_matching_path,
        expected=txt_expected_path,
        max_diff_pixels=-1, max_diff_ratio=-1.0,
        verify_text=True,
    )
    print(f"  matching text  : passed={r_match.passed}  "
          f"text_passed={r_match.text_result.passed}")
    print(f"    expected: {r_match.text_result.expected_text!r}")
    print(f"    actual  : {r_match.text_result.actual_text!r}")

    # Mismatched text → should fail even with pixel gates off
    r_diff = compare_images(
        actual=txt_mismatch_path,
        expected=txt_expected_path,
        max_diff_pixels=-1, max_diff_ratio=-1.0,
        verify_text=True,
    )
    print(f"  mismatched text: passed={r_diff.passed}  "
          f"text_passed={r_diff.text_result.passed}")
    diff_lines = r_diff.text_result.diff_lines
    if diff_lines:
        print("  diff:")
        for line in diff_lines:
            print(f"    {line}", end="")

except ImportError as e:
    print(f"  Skipped: {e}")
except Exception as e:
    print(f"  OCR unavailable ({type(e).__name__}: {e}) — install Tesseract to run this demo")

# ── 6. Open the GUI viewer ───────────────────────────────────────────────────
print("\nOpening viewer…  D = diff overlay · B = bounding boxes · T = text · ← → = slide")
app = ComparisonViewer(
    actual_path=actual_path,
    expected_path=expected_path,
    result=result,
)
app.mainloop()
