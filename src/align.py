"""
Image alignment helpers for same-size images with misaligned content.

Both images have the same canvas resolution but the UI elements inside are at
different positions — caused by differing padding, margins, or template origins.

All methods keep the output at the original canvas size; they warp actual
pixels to match the expected layout before pixelmatch runs.

Strategy guide
--------------
  phase_correlation  Recommended first choice. Fast FFT-based sub-pixel
                     translation detection (no convergence step). Works when
                     ALL elements are shifted by the same global offset — the
                     most common case for different-padding templates.
                     Deps: opencv-python-headless

  auto_crop          Strip background colour bordering the content in both
                     images, then pad both back to the same canvas size. This
                     normalises where content starts, removing false positives
                     caused by different amounts of surrounding whitespace.
                     Deps: Pillow only (no OpenCV needed)

  ecc                Enhanced Correlation Coefficient optimisation. Slower
                     than phase_correlation but more robust for sub-pixel
                     or combined translation+rotation shifts.
                     Deps: opencv-python-headless

  orb                ORB keypoint matching + homography. Handles perspective
                     distortion. Overkill for most UI screenshots.
                     Deps: opencv-python-headless

Usage
-----
  from src.align import align_images

  actual_aligned, expected_aligned = align_images(
      actual_img, expected_img, method="phase_correlation"
  )
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from PIL import Image


AlignMethod = Literal["phase_correlation", "auto_crop", "ecc", "orb", "none"]


# ── Public API ───────────────────────────────────────────────────────────────

def align_images(
    actual: Image.Image,
    expected: Image.Image,
    method: AlignMethod = "phase_correlation",
    *,
    ecc_motion: str = "translation",  # "translation" | "euclidean" | "affine"
    ecc_iterations: int = 1000,
    ecc_eps: float = 1e-6,
    crop_bg_color: tuple[int, ...] | None = None,  # None = auto-detect from corners
) -> tuple[Image.Image, Image.Image]:
    """
    Warp actual so its content aligns with expected before pixel comparison.

    Both images must be the same canvas size. Elements inside may be at
    different positions due to different padding/margins between templates.

    Parameters
    ----------
    method:
        'phase_correlation' — fastest; detects global x/y shift via FFT
        'auto_crop'         — strips background border, normalises content origin
        'ecc'               — iterative optimisation, handles rotation too
        'orb'               — feature-matching homography, handles distortion
        'none'              — no preprocessing

    Returns
    -------
    (actual_aligned, expected)
        actual is warped to match the layout of expected; both are the same size.
    """
    if method == "none":
        return actual, expected

    if method == "phase_correlation":
        return _align_phase_correlation(actual, expected)

    if method == "auto_crop":
        return _auto_crop(actual, expected, bg_color=crop_bg_color)

    if method == "ecc":
        return _align_ecc(actual, expected, motion_type=ecc_motion,
                          max_iter=ecc_iterations, eps=ecc_eps)

    if method == "orb":
        return _align_orb(actual, expected)

    raise ValueError(f"Unknown align method: {method!r}. "
                     "Choose from 'phase_correlation', 'auto_crop', 'ecc', 'orb', 'none'.")


# ── Strategy 1: Phase correlation (FFT-based global translation) ──────────────

def _align_phase_correlation(
    actual: Image.Image,
    expected: Image.Image,
) -> tuple[Image.Image, Image.Image]:
    """
    Detect the global x/y shift between actual and expected using phase
    correlation (FFT cross-power spectrum), then warp actual to match
    expected's content position.

    This is the fastest alignment method and the best default for same-size
    images where all UI elements are shifted by a uniform padding/margin
    difference. A sub-pixel peak is found nearly instantly — no iterative
    convergence required.

    Falls back to auto_crop if OpenCV is not installed.
    """
    try:
        import cv2
    except ImportError:
        return _auto_crop(actual, expected)

    import numpy as np

    a_gray = np.array(actual.convert("L"), dtype=np.float32)
    e_gray = np.array(expected.convert("L"), dtype=np.float32)

    # phaseCorrelate: returns shift that moves src toward template
    # i.e. expected = warpAffine(actual, shift)
    shift, _response = cv2.phaseCorrelate(a_gray, e_gray)
    dx, dy = shift  # sub-pixel; round to nearest integer pixel

    M = np.float32([[1, 0, round(dx)], [0, 1, round(dy)]])
    h, w = e_gray.shape
    a_arr = np.array(actual.convert("RGBA"))
    aligned = cv2.warpAffine(a_arr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    return Image.fromarray(aligned, "RGBA"), expected.convert("RGBA")


# ── Strategy 2: Auto-crop background borders ─────────────────────────────────

def _auto_crop(
    actual: Image.Image,
    expected: Image.Image,
    bg_color: tuple[int, ...] | None = None,
) -> tuple[Image.Image, Image.Image]:
    """
    Strip uniform background colour from the borders of both images, then
    pad both back to the same canvas size (padding with white).

    For same-size images where content is surrounded by different amounts of
    whitespace (or a solid background colour), this normalises where content
    starts — effectively removing false positives caused by one template having
    20 px of padding where the other has 40 px.

    bg_color: explicit RGBA background colour to strip. If None, the colour is
              sampled from the top-left corner of each image individually.
    """
    a_rgba = actual.convert("RGBA")
    e_rgba = expected.convert("RGBA")

    a_cropped = _crop_to_content(a_rgba, bg_color)
    e_cropped = _crop_to_content(e_rgba, bg_color)

    # Unify sizes (pad the smaller one to avoid stretching content)
    a_out, e_out = _pad_to_same_size(a_cropped, e_cropped)
    return a_out, e_out


def _crop_to_content(img: Image.Image, bg: tuple[int, ...] | None) -> Image.Image:
    """Crop away uniform border whose colour matches bg (or the top-left pixel)."""
    if bg is None:
        bg = img.getpixel((0, 0))
    # getbbox returns None only for fully uniform images
    bbox = _bbox_excluding_color(img, bg)
    if bbox is None:
        return img
    return img.crop(bbox)


def _bbox_excluding_color(
    img: Image.Image, color: tuple[int, ...]
) -> tuple[int, int, int, int] | None:
    """Return bounding box of pixels that differ from `color`."""
    arr = np.array(img)
    mask = np.any(arr != np.array(color, dtype=arr.dtype), axis=-1)
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return None
    rmin, rmax = int(np.argmax(rows)), int(len(rows) - 1 - np.argmax(rows[::-1]))
    cmin, cmax = int(np.argmax(cols)), int(len(cols) - 1 - np.argmax(cols[::-1]))
    return (cmin, rmin, cmax + 1, rmax + 1)


def _pad_to_same_size(
    a: Image.Image, b: Image.Image
) -> tuple[Image.Image, Image.Image]:
    """Pad both images with white to the union bounding size."""
    w = max(a.width, b.width)
    h = max(a.height, b.height)
    if a.size == (w, h) and b.size == (w, h):
        return a, b

    def _pad(img: Image.Image) -> Image.Image:
        out = Image.new("RGBA", (w, h), (255, 255, 255, 255))
        out.paste(img, (0, 0))
        return out

    return _pad(a), _pad(b)


# ── Strategy 3: ECC alignment (OpenCV) ───────────────────────────────────────

def _align_ecc(
    actual: Image.Image,
    expected: Image.Image,
    motion_type: str = "translation",
    max_iter: int = 1000,
    eps: float = 1e-6,
) -> tuple[Image.Image, Image.Image]:
    """
    Use OpenCV's Enhanced Correlation Coefficient (ECC) algorithm to find the
    warp that best maps actual → expected, then apply it.

    motion_type: "translation" | "euclidean" | "affine"
        - "translation" : x/y shift only (fastest, handles padding/scroll)
        - "euclidean"   : translation + rotation
        - "affine"      : translation + rotation + scale + shear
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python is required for ECC alignment. "
            "Run: pip install opencv-python-headless"
        ) from exc

    motion_map = {
        "translation": cv2.MOTION_TRANSLATION,
        "euclidean": cv2.MOTION_EUCLIDEAN,
        "affine": cv2.MOTION_AFFINE,
    }
    if motion_type not in motion_map:
        raise ValueError(f"Unknown motion_type: {motion_type!r}. "
                         "Choose from 'translation', 'euclidean', 'affine'.")

    # Work in grayscale for ECC
    a_gray = np.array(actual.convert("L"), dtype=np.float32)
    e_gray = np.array(expected.convert("L"), dtype=np.float32)

    # Resize actual to expected size if dimensions differ
    if a_gray.shape != e_gray.shape:
        actual = actual.resize(expected.size, Image.LANCZOS)
        a_gray = np.array(actual.convert("L"), dtype=np.float32)

    motion_cv = motion_map[motion_type]
    if motion_type in ("translation", "euclidean"):
        warp_matrix = np.eye(2, 3, dtype=np.float32)
    else:
        warp_matrix = np.eye(2, 3, dtype=np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, eps)

    try:
        _, warp_matrix = cv2.findTransformECC(
            e_gray, a_gray, warp_matrix, motion_cv, criteria
        )
    except cv2.error as exc:
        # ECC can fail to converge on very different images — fall back to crop
        import warnings
        warnings.warn(
            f"ECC alignment failed ({exc}); falling back to auto_crop.", stacklevel=3
        )
        return _auto_crop(actual, expected)

    h, w = e_gray.shape
    a_arr = np.array(actual.convert("RGBA"))
    aligned_arr = cv2.warpAffine(
        a_arr, warp_matrix, (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )

    actual_aligned = Image.fromarray(aligned_arr, "RGBA")
    return actual_aligned, expected.convert("RGBA")


# ── Strategy 4: ORB feature matching (OpenCV) ────────────────────────────────

def _align_orb(
    actual: Image.Image,
    expected: Image.Image,
) -> tuple[Image.Image, Image.Image]:
    """
    ORB keypoint matching + homography warp. Handles perspective distortion.
    Falls back to auto_crop if not enough matches are found.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python is required for ORB alignment. "
            "Run: pip install opencv-python-headless"
        ) from exc

    MIN_MATCHES = 10

    a_gray = np.array(actual.convert("L"))
    e_gray = np.array(expected.convert("L"))

    orb = cv2.ORB_create(nfeatures=2000)
    kp_a, des_a = orb.detectAndCompute(a_gray, None)
    kp_e, des_e = orb.detectAndCompute(e_gray, None)

    if des_a is None or des_e is None or len(kp_a) < MIN_MATCHES:
        import warnings
        warnings.warn("ORB: not enough keypoints; falling back to auto_crop.", stacklevel=3)
        return _auto_crop(actual, expected)

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw = matcher.knnMatch(des_a, des_e, k=2)

    # Lowe's ratio test
    good = [m for m, n in raw if m.distance < 0.75 * n.distance]
    if len(good) < MIN_MATCHES:
        import warnings
        warnings.warn(
            f"ORB: only {len(good)} good matches (need {MIN_MATCHES}); "
            "falling back to auto_crop.", stacklevel=3
        )
        return _auto_crop(actual, expected)

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_e = np.float32([kp_e[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(pts_a, pts_e, cv2.RANSAC, 5.0)
    if H is None:
        import warnings
        warnings.warn("ORB: homography failed; falling back to auto_crop.", stacklevel=3)
        return _auto_crop(actual, expected)

    h, w = e_gray.shape
    a_arr = np.array(actual.convert("RGBA"))
    aligned_arr = cv2.warpPerspective(a_arr, H, (w, h), borderMode=cv2.BORDER_REPLICATE)
    actual_aligned = Image.fromarray(aligned_arr, "RGBA")
    return actual_aligned, expected.convert("RGBA")
