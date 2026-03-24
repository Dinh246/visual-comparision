"""
Image comparison module using pixelmatch.

pixelmatch is the Python port of the same JS library Playwright uses internally.
It performs perceptual pixel-level diffing with anti-aliasing detection.

Install: pip install pixelmatch Pillow opencv-python-headless
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pixelmatch.contrib.PIL import pixelmatch

from .align import AlignMethod, align_images


# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class DiffRegion:
    """
    Bounding box of a contiguous cluster of differing pixels.

    Coordinates are in the compared image's pixel space (after any alignment).
    """
    x: int            # left edge
    y: int            # top edge
    width: int        # bounding-box width
    height: int       # bounding-box height
    pixel_count: int  # number of differing pixels inside this region

    @property
    def center(self) -> tuple[int, int]:
        """(cx, cy) centre of the bounding box."""
        return (self.x + self.width // 2, self.y + self.height // 2)

    @property
    def area(self) -> int:
        """Total pixels in the bounding box (not just differing ones)."""
        return self.width * self.height

    def __repr__(self) -> str:
        cx, cy = self.center
        return (
            f"DiffRegion(x={self.x}, y={self.y}, "
            f"w={self.width}, h={self.height}, "
            f"center=({cx},{cy}), pixels={self.pixel_count})"
        )


@dataclass
class CompareResult:
    """Result of an image comparison."""

    diff_pixels: int
    """Number of pixels that differ beyond the threshold."""

    total_pixels: int
    """Total number of pixels in the image."""

    diff_ratio: float
    """Fraction of differing pixels: diff_pixels / total_pixels."""

    passed: bool
    """True when the comparison is within the allowed tolerances."""

    diff_image: Image.Image
    """Rendered diff image (red highlights on a dimmed background)."""

    diff_regions: list[DiffRegion] = field(default_factory=list)
    """
    List of bounding boxes around each contiguous cluster of differing pixels.
    Each region has .x .y .width .height .center and .pixel_count.
    Populated only when detect_regions=True is passed to compare_images().
    """

    text_result: TextResult | None = field(default=None)
    """
    OCR text comparison result.  None when verify_text=False (default).
    When verify_text=True, contains the text extracted from both images and
    a passed flag — True means 100% content match.
    A text mismatch causes the overall result.passed to be False.
    """

    @property
    def diff_percentage(self) -> float:
        """Percentage of differing pixels (0–100)."""
        return self.diff_ratio * 100


@dataclass
class TextResult:
    """
    Result of OCR-based text content verification.

    Text is extracted from both images using Tesseract OCR, then normalised
    (trailing whitespace stripped per line, blank surrounding lines removed)
    and compared character-by-character.  passed=True means 100% match.
    """

    actual_text: str
    """Normalised text extracted from the actual image via OCR."""

    expected_text: str
    """Normalised text extracted from the expected image via OCR."""

    passed: bool
    """True when actual_text == expected_text (100% content match)."""

    @property
    def diff_lines(self) -> list[str]:
        """Unified diff lines showing exactly what changed (empty list if passed)."""
        import difflib
        return list(difflib.unified_diff(
            self.expected_text.splitlines(keepends=True),
            self.actual_text.splitlines(keepends=True),
            fromfile="expected",
            tofile="actual",
        ))


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load(src: str | Path | Image.Image) -> Image.Image:
    """Accept a file path or an already-opened PIL Image."""
    if isinstance(src, Image.Image):
        return src
    return Image.open(src)


def _normalize_text(raw: str) -> str:
    """Strip OCR noise: trailing whitespace per line, blank border lines."""
    lines = [line.rstrip() for line in raw.splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def _extract_text(img: Image.Image) -> str:
    """
    OCR an image and return normalised text.

    Requires pytesseract (pip install pytesseract) and the Tesseract engine:
      macOS:  brew install tesseract
      Linux:  apt install tesseract-ocr
    """
    try:
        import pytesseract
    except ImportError as exc:
        raise ImportError(
            "pytesseract is required for text verification.\n"
            "Install: pip install pytesseract\n"
            "Tesseract engine: brew install tesseract  (macOS) "
            "or  apt install tesseract-ocr  (Linux)"
        ) from exc
    raw = pytesseract.image_to_string(img.convert("RGB"))
    return _normalize_text(raw)


def find_diff_regions(
    diff_image: Image.Image,
    *,
    min_pixels: int = 1,
    dilate_px: int = 4,
) -> list[DiffRegion]:
    """
    Detect bounding boxes of contiguous differing-pixel clusters in a diff image.

    Uses OpenCV connected-component analysis on the red channel of the diff image
    (pixelmatch marks differences in red).

    Parameters
    ----------
    diff_image:
        The RGBA diff image returned by compare_images() / pixelmatch.
    min_pixels:
        Minimum number of differing pixels for a region to be included.
        Filters out single-pixel noise.
    dilate_px:
        Dilate the mask by this many pixels before finding components, so that
        nearby diff pixels are merged into a single region. Default 4.

    Returns
    -------
    List of DiffRegion sorted by pixel_count descending (largest diff first).
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python-headless is required for region detection. "
            "Run: pip install opencv-python-headless"
        ) from exc

    arr = np.array(diff_image.convert("RGBA"))

    # pixelmatch draws diffs in red: R is high, G and B are near 0
    red_mask = (
        (arr[:, :, 0].astype(np.int16) - arr[:, :, 1].astype(np.int16) > 80) &
        (arr[:, :, 0].astype(np.int16) - arr[:, :, 2].astype(np.int16) > 80) &
        (arr[:, :, 3] > 10)
    ).astype(np.uint8) * 255

    if dilate_px > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1)
        )
        red_mask = cv2.dilate(red_mask, kernel)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        red_mask, connectivity=8
    )

    regions: list[DiffRegion] = []
    for label_idx in range(1, n_labels):          # 0 = background
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        # Count actual diff pixels (pre-dilation) inside this bounding box
        orig_mask = (
            (arr[y:y+h, x:x+w, 0].astype(np.int16) -
             arr[y:y+h, x:x+w, 1].astype(np.int16) > 80)
        )
        raw_count = int(orig_mask.sum())
        if raw_count < min_pixels:
            continue
        regions.append(DiffRegion(x=x, y=y, width=w, height=h, pixel_count=raw_count))

    regions.sort(key=lambda r: r.pixel_count, reverse=True)
    return regions


# ── Shift-tolerance filter ───────────────────────────────────────────────────

def _apply_shift_tolerance(
    actual: Image.Image,
    expected: Image.Image,
    diff_img: Image.Image,
    max_shift: int,
    threshold: float,
) -> tuple[int, Image.Image]:
    """
    Non-destructive spatial acceptance range.

    For every pixel flagged as different by pixelmatch, check whether actual's
    colour at that position matches (within threshold) any pixel in expected's
    (2*max_shift+1) × (2*max_shift+1) neighbourhood.  If it does, the pixel is
    considered "within the acceptable shift range" and is NOT counted as a true
    difference.  Neither image is modified — only the diff annotation changes.

    Returns
    -------
    (truly_diff_count, updated_diff_image)
        Pixels removed from the diff count are restored to expected's colour in
        the diff image so the viewer only highlights genuine mismatches.
    """
    arr_a = np.array(actual.convert("RGB"), dtype=np.int32)
    arr_e = np.array(expected.convert("RGB"), dtype=np.int32)
    diff_rgba = np.array(diff_img)            # RGBA uint8
    exp_rgba  = np.array(expected.convert("RGBA"))

    h, w = arr_a.shape[:2]
    tol = int(threshold * 255)

    # Identify pixels flagged red by pixelmatch (R-G > 80 and R-B > 80)
    r = diff_rgba[:, :, 0].astype(np.int32)
    g = diff_rgba[:, :, 1].astype(np.int32)
    b = diff_rgba[:, :, 2].astype(np.int32)
    flagged_mask = (r - g > 80) & (r - b > 80)

    if not flagged_mask.any():
        return 0, diff_img

    ys, xs = np.where(flagged_mask)

    # accept[i] = True when pixel i can be explained by a shift ≤ max_shift
    accept = np.zeros(len(ys), dtype=bool)

    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            ny = np.clip(ys + dy, 0, h - 1)
            nx = np.clip(xs + dx, 0, w - 1)
            # Colour distance between actual pixel and shifted expected neighbour
            close = np.all(
                np.abs(arr_e[ny, nx] - arr_a[ys, xs]) <= tol,
                axis=1,
            )
            accept |= close

    # Restore accepted (within-range) pixels to expected's colour in the diff
    diff_out = diff_rgba.copy()
    acc_ys, acc_xs = ys[accept], xs[accept]
    diff_out[acc_ys, acc_xs] = exp_rgba[acc_ys, acc_xs]

    truly_diff = int((~accept).sum())
    return truly_diff, Image.fromarray(diff_out, "RGBA")


# ── Main API ──────────────────────────────────────────────────────────────────

def compare_images(
    actual: str | Path | Image.Image,
    expected: str | Path | Image.Image,
    *,
    max_diff_pixels: int = 0,
    max_diff_ratio: float = 0.0,
    threshold: float = 0.1,
    include_aa: bool = False,
    output_diff: str | Path | None = None,
    # Alignment options (for images with different padding/margins/offsets)
    align: "AlignMethod" = "none",
    align_kwargs: dict[str, Any] | None = None,
    # Spatial acceptance range (non-destructive alternative to alignment)
    max_shift: int = 0,
    # Text content verification via OCR (requires pytesseract + tesseract)
    verify_text: bool = False,
    # Region detection
    detect_regions: bool = True,
    region_min_pixels: int = 1,
    region_dilate_px: int = 4,
) -> CompareResult:
    """
    Compare two images and return a CompareResult.

    Mirrors Playwright's visual-comparison API:
      - max_diff_pixels: absolute number of differing pixels allowed (0 = none).
      - max_diff_ratio:  fraction of total pixels allowed to differ (0.0 = none).
    If EITHER tolerance is exceeded, the result is marked as failed.
    Set max_diff_pixels=-1 to disable the pixel-count check entirely.
    Set max_diff_ratio=-1.0 to disable the ratio check entirely.

    Parameters
    ----------
    actual:
        Path to (or PIL Image of) the image being tested.
    expected:
        Path to (or PIL Image of) the reference/baseline image.
    max_diff_pixels:
        Maximum number of different pixels before the comparison fails.
        Default 0 (no difference allowed).
    max_diff_ratio:
        Maximum ratio (0–1) of different pixels before the comparison fails.
        Default 0.0 (no difference allowed).
    threshold:
        Per-pixel colour-difference sensitivity passed to pixelmatch (0–1).
        Lower values are more strict. Default 0.1.
    include_aa:
        When True, anti-aliased pixels are counted as differences.
        Default False (anti-aliased pixels are ignored).
    output_diff:
        Optional path to save the diff image as a PNG.
    align:
        Pre-process images before comparing to handle layout mismatches:
          "none"      — no preprocessing (default)
          "auto_crop" — trim uniform background borders (Pillow only, fast)
          "ecc"       — OpenCV ECC registration; best for scroll/padding offsets
          "orb"       — OpenCV ORB feature matching; handles perspective shifts
    align_kwargs:
        Extra keyword arguments forwarded to align_images() (e.g. ecc_motion,
        crop_bg_color). See src/align.py for details.
    max_shift:
        Non-destructive spatial acceptance range (pixels). When > 0, diff pixels
        that can be explained by a positional shift of ≤ max_shift px in any
        direction are NOT counted as true differences. Neither image is modified.
        Use this instead of align= when you want tolerance without correction.
        Default 0 (disabled).
    verify_text:
        When True, extract text from both images via Tesseract OCR and compare
        them exactly (100% content match required). Any text difference causes
        result.passed=False regardless of pixel tolerances. Requires pytesseract
        and the Tesseract binary. Default False.
    detect_regions:
        When True (default), populate result.diff_regions with bounding boxes
        of each contiguous cluster of differing pixels. Requires opencv.
    region_min_pixels:
        Minimum number of differing pixels for a region to be reported.
    region_dilate_px:
        Dilation radius (px) used to merge nearby diff pixels into one region.

    Returns
    -------
    CompareResult
        .diff_pixels     — total differing pixel count
        .diff_ratio      — fraction of image that differs
        .passed          — True when within all tolerances (pixel + text)
        .diff_image      — RGBA image with red diff highlights
        .diff_regions    — list of DiffRegion (x, y, w, h, center, pixel_count)
        .text_result     — TextResult if verify_text=True, else None
    """
    img_actual = _load(actual).convert("RGBA")
    img_expected = _load(expected).convert("RGBA")

    # ── Optional alignment pre-processing ────────────────────────────────────
    if align != "none":
        img_actual, img_expected = align_images(
            img_actual, img_expected,
            method=align,
            **(align_kwargs or {}),
        )

    if img_actual.size != img_expected.size:
        raise ValueError(
            f"Image sizes do not match after alignment: "
            f"actual={img_actual.size}, expected={img_expected.size}. "
            f"Try align='auto_crop' or align='ecc'."
        )

    diff_img = Image.new("RGBA", img_actual.size)

    diff_pixels: int = pixelmatch(
        img_actual,
        img_expected,
        diff_img,
        threshold=threshold,
        includeAA=include_aa,
    )

    # ── Spatial acceptance range (non-destructive) ───────────────────────────
    if max_shift > 0 and diff_pixels > 0:
        diff_pixels, diff_img = _apply_shift_tolerance(
            img_actual, img_expected, diff_img, max_shift, threshold
        )

    total_pixels = img_actual.size[0] * img_actual.size[1]
    diff_ratio = diff_pixels / total_pixels if total_pixels else 0.0

    # ── Text content verification (OCR) ─────────────────────────────────────
    text_result: TextResult | None = None
    if verify_text:
        actual_ocr = _extract_text(img_actual)
        expected_ocr = _extract_text(img_expected)
        text_result = TextResult(
            actual_text=actual_ocr,
            expected_text=expected_ocr,
            passed=actual_ocr == expected_ocr,
        )

    # ── Tolerances check ─────────────────────────────────────────────────────
    pixel_ok = max_diff_pixels < 0 or diff_pixels <= max_diff_pixels
    ratio_ok = max_diff_ratio < 0 or diff_ratio <= max_diff_ratio
    text_ok  = text_result is None or text_result.passed
    passed = pixel_ok and ratio_ok and text_ok

    if output_diff is not None:
        diff_img.save(output_diff)

    # ── Region detection (bounding boxes of differing clusters) ──────────────
    regions: list[DiffRegion] = []
    if detect_regions and diff_pixels > 0:
        try:
            regions = find_diff_regions(
                diff_img,
                min_pixels=region_min_pixels,
                dilate_px=region_dilate_px,
            )
        except ImportError:
            pass  # opencv not installed — silently skip

    return CompareResult(
        diff_pixels=diff_pixels,
        total_pixels=total_pixels,
        diff_ratio=diff_ratio,
        passed=passed,
        diff_image=diff_img,
        diff_regions=regions,
        text_result=text_result,
    )
