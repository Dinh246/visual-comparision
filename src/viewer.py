"""
Visual comparison viewer — tkinter GUI.

Displays actual and expected images side-by-side with a draggable
divider (swipe-to-compare), a diff overlay, and annotated bounding boxes
for each detected diff region.

Usage (run as a module from the project root)
-----
  python -m src.viewer actual.png expected.png
  python -m src.viewer actual.png expected.png --max-diff-pixels 50
  python -m src.viewer actual.png expected.png --max-diff-ratio 0.01
  python -m src.viewer actual.png expected.png --align auto_crop
  python -m src.viewer actual.png expected.png --align ecc

Keyboard shortcuts
------------------
  ← / →        Move divider left/right (10 px per press)
  D            Toggle diff overlay
  B            Toggle diff region bounding boxes
  R            Reset divider to centre
  Q / Escape   Quit
"""

from __future__ import annotations

import argparse
import tkinter as tk
from tkinter import ttk
from pathlib import Path

from PIL import Image, ImageTk

from .compare import compare_images, CompareResult

# ── sizing constants ────────────────────────────────────────────────────────
CANVAS_MAX_W = 1200
CANVAS_MAX_H = 700
DIVIDER_W = 3          # width of the drag divider line (px)
HANDLE_RADIUS = 14     # radius of the circle drag handle (px)

# Colours for region bounding boxes (cycle through for multiple regions)
REGION_COLORS = ["#fab387", "#a6e3a1", "#89dceb", "#cba6f7", "#f9e2af", "#f38ba8"]


class ComparisonViewer(tk.Tk):
    """Main application window."""

    def __init__(
        self,
        actual_path: str | Path,
        expected_path: str | Path,
        result: CompareResult,
    ) -> None:
        super().__init__()

        self.title("Visual Comparison Viewer")
        self.resizable(False, False)

        self._result = result
        self._show_diff = False
        self._show_regions = False
        self._show_text_panel = False

        # ── prepare display images ──────────────────────────────────────────
        actual_img = Image.open(actual_path).convert("RGBA")
        expected_img = Image.open(expected_path).convert("RGBA")
        diff_img = result.diff_image

        # Scale all images to fit within CANVAS_MAX_W × CANVAS_MAX_H
        self._scale = min(
            CANVAS_MAX_W / actual_img.width,
            CANVAS_MAX_H / actual_img.height,
            1.0,  # never upscale
        )
        w = int(actual_img.width * self._scale)
        h = int(actual_img.height * self._scale)

        def _resize(img: Image.Image) -> Image.Image:
            return img.resize((w, h), Image.LANCZOS)

        self._actual_tk = ImageTk.PhotoImage(_resize(actual_img))
        self._expected_tk = ImageTk.PhotoImage(_resize(expected_img))
        self._diff_tk = ImageTk.PhotoImage(_resize(diff_img))
        # Cache full-size PIL images for split-crop rendering
        self._actual_pil = _resize(actual_img)
        self._expected_pil = _resize(expected_img)

        self._canvas_w = w
        self._canvas_h = h
        self._divider_x = w // 2  # starts at centre

        # ── build UI ────────────────────────────────────────────────────────
        self._build_header()
        self._build_canvas()
        self._build_slider()
        self._build_toolbar()        
        self._build_text_panel()   # created but hidden; toggled with T        self._build_statusbar()

        # ── key bindings ────────────────────────────────────────────────────
        self.bind("<Left>",   lambda _: self._move_divider(-10))
        self.bind("<Right>",  lambda _: self._move_divider(10))
        self.bind("d",        lambda _: self._toggle_diff())
        self.bind("D",        lambda _: self._toggle_diff())
        self.bind("b",        lambda _: self._toggle_regions())
        self.bind("B",        lambda _: self._toggle_regions())
        self.bind("t",        lambda _: self._toggle_text_panel())
        self.bind("T",        lambda _: self._toggle_text_panel())
        self.bind("r",        lambda _: self._reset_divider())
        self.bind("R",        lambda _: self._reset_divider())
        self.bind("<Escape>", lambda _: self.destroy())
        self.bind("q",        lambda _: self.destroy())
        self.bind("Q",        lambda _: self.destroy())

        self._render()

    # ── UI builders ──────────────────────────────────────────────────────────

    def _build_header(self) -> None:
        header = tk.Frame(self, bg="#1e1e2e", pady=6)
        header.pack(fill=tk.X)
        lbl = {"bg": "#1e1e2e", "fg": "#cdd6f4", "font": ("Helvetica", 11)}
        tk.Label(header, text="◀  Actual",   **lbl).pack(side=tk.LEFT,  padx=14)
        tk.Label(header, text="Expected  ▶", **lbl).pack(side=tk.RIGHT, padx=14)
        tk.Label(header, text="Drag divider  ·  ← → keys  ·  D = diff  ·  B = boxes  ·  T = text  ·  R = reset",
                 **lbl).pack()

    def _build_canvas(self) -> None:
        frame = tk.Frame(self, bg="#11111b")
        frame.pack()
        self._canvas = tk.Canvas(
            frame,
            width=self._canvas_w,
            height=self._canvas_h,
            cursor="sb_h_double_arrow",
            highlightthickness=0,
            bg="#11111b",
        )
        self._canvas.pack()
        self._canvas.bind("<ButtonPress-1>", self._on_drag_start)
        self._canvas.bind("<B1-Motion>",     self._on_drag)

    def _build_slider(self) -> None:
        self._slider_var = tk.IntVar(value=self._canvas_w // 2)
        ttk.Scale(
            self,
            from_=0, to=self._canvas_w,
            orient=tk.HORIZONTAL,
            variable=self._slider_var,
            command=self._on_slider_change,
            length=self._canvas_w,
        ).pack(fill=tk.X, padx=0, pady=2)

    def _build_toolbar(self) -> None:
        bar = tk.Frame(self, bg="#1e1e2e", pady=4)
        bar.pack(fill=tk.X)
        btn = {
            "bg": "#313244", "fg": "#cdd6f4",
            "activebackground": "#45475a", "activeforeground": "#cdd6f4",
            "relief": tk.FLAT, "padx": 12, "pady": 4,
            "font": ("Helvetica", 10), "cursor": "hand2",
        }
        self._diff_btn = tk.Button(
            bar, text="Show Diff  [D]", command=self._toggle_diff, **btn)
        self._diff_btn.pack(side=tk.LEFT, padx=6)

        region_count = len(self._result.diff_regions)
        self._region_btn = tk.Button(
            bar,
            text=f"Show Boxes  [B]  ({region_count})",
            command=self._toggle_regions,
            **btn,
        )
        self._region_btn.pack(side=tk.LEFT, padx=6)

        tr = self._result.text_result
        text_badge = "" if tr is None else (" ✓" if tr.passed else " ✗")
        self._text_btn = tk.Button(
            bar,
            text=f"Text Diff  [T]{text_badge}",
            command=self._toggle_text_panel,
            **btn,
        )
        self._text_btn.pack(side=tk.LEFT, padx=6)

        tk.Button(bar, text="Reset  [R]", command=self._reset_divider, **btn).pack(
            side=tk.LEFT, padx=6)
        tk.Button(bar, text="Quit  [Q]", command=self.destroy, **btn).pack(
            side=tk.RIGHT, padx=6)

    def _build_statusbar(self) -> None:
        r = self._result
        passed = r.passed
        bg, fg = ("#a6e3a1", "#1e1e2e") if passed else ("#f38ba8", "#1e1e2e")
        badge = "✓  PASSED" if passed else "✗  FAILED"
        region_txt = f"  regions: {len(r.diff_regions)}" if r.diff_regions else ""
        text_txt = ""
        if r.text_result is not None:
            text_txt = "  text: ✓" if r.text_result.passed else "  text: ✗"
        details = (
            f"  diff pixels: {r.diff_pixels:,} / {r.total_pixels:,}"
            f"  ({r.diff_percentage:.4f} %){region_txt}{text_txt}"
        )
        bar = tk.Frame(self, bg=bg, pady=5)
        self._statusbar_frame = bar
        bar.pack(fill=tk.X, side=tk.BOTTOM)
        tk.Label(bar, text=badge + details, bg=bg, fg=fg,
                 font=("Helvetica", 11, "bold")).pack()

    # ── rendering ────────────────────────────────────────────────────────────

    def _render(self) -> None:
        c = self._canvas
        c.delete("all")
        x, h = self._divider_x, self._canvas_h

        if self._show_diff:
            c.create_image(0, 0, anchor=tk.NW, image=self._diff_tk)
        else:
            self._render_split(x)

        if self._show_regions:
            self._render_region_boxes()

        # Divider line + handle (not shown in diff mode to keep it uncluttered)
        if not self._show_diff:
            mid_y = h // 2
            c.create_line(x, 0, x, h, fill="white", width=DIVIDER_W)
            c.create_oval(
                x - HANDLE_RADIUS, mid_y - HANDLE_RADIUS,
                x + HANDLE_RADIUS, mid_y + HANDLE_RADIUS,
                fill="#cba6f7", outline="white", width=2,
            )
            c.create_text(x, mid_y, text="⟨⟩", fill="white",
                          font=("Helvetica", 10, "bold"))

    def _render_split(self, split_x: int) -> None:
        """
        Draw actual on the left of split_x, expected on the right.
        Uses PIL crop so tkinter doesn't need native clipping support.
        """
        c = self._canvas
        w, h = self._canvas_w, self._canvas_h

        # Right side: expected (full, as background)
        c.create_image(0, 0, anchor=tk.NW, image=self._expected_tk)

        # Left side: actual cropped to [0 .. split_x]
        if split_x > 0:
            left = min(split_x, w)
            cropped = self._actual_pil.crop((0, 0, left, h))
            self._actual_crop_tk = ImageTk.PhotoImage(cropped)
            c.create_image(0, 0, anchor=tk.NW, image=self._actual_crop_tk)

    def _render_region_boxes(self) -> None:
        """Draw labelled bounding boxes for each diff region (scaled to canvas)."""
        c = self._canvas
        s = self._scale
        for i, region in enumerate(self._result.diff_regions):
            color = REGION_COLORS[i % len(REGION_COLORS)]
            rx = int(region.x * s)
            ry = int(region.y * s)
            rw = max(int(region.width  * s), 2)
            rh = max(int(region.height * s), 2)
            # Bounding rectangle
            c.create_rectangle(rx, ry, rx + rw, ry + rh,
                                outline=color, width=2)
            # Label: index + pixel count
            cx, cy = region.center
            label = f"#{i+1}  {region.pixel_count}px"
            # Small badge background
            c.create_rectangle(
                int(cx * s) - 2, int(cy * s) - 8,
                int(cx * s) + len(label) * 6 + 2, int(cy * s) + 8,
                fill="#1e1e2e", outline=color, width=1,
            )
            c.create_text(int(cx * s) + len(label) * 3, int(cy * s),
                          text=label, fill=color,
                          font=("Helvetica", 8, "bold"))

    # ── interaction ──────────────────────────────────────────────────────────

    def _on_drag_start(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        self._divider_x = max(0, min(event.x, self._canvas_w))
        self._slider_var.set(self._divider_x)
        self._render()

    def _on_drag(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        self._divider_x = max(0, min(event.x, self._canvas_w))
        self._slider_var.set(self._divider_x)
        self._render()

    def _on_slider_change(self, value: str) -> None:
        self._divider_x = int(float(value))
        self._render()

    def _move_divider(self, delta: int) -> None:
        self._divider_x = max(0, min(self._divider_x + delta, self._canvas_w))
        self._slider_var.set(self._divider_x)
        self._render()

    def _reset_divider(self) -> None:
        self._divider_x = self._canvas_w // 2
        self._slider_var.set(self._divider_x)
        self._render()

    def _toggle_diff(self) -> None:
        self._show_diff = not self._show_diff
        if self._show_diff:
            self._diff_btn.config(text="Hide Diff  [D]", bg="#cba6f7", fg="#1e1e2e")
        else:
            self._diff_btn.config(text="Show Diff  [D]", bg="#313244", fg="#cdd6f4")
        self._render()

    def _toggle_regions(self) -> None:
        self._show_regions = not self._show_regions
        if self._show_regions:
            self._region_btn.config(bg="#fab387", fg="#1e1e2e")
        else:
            self._region_btn.config(bg="#313244", fg="#cdd6f4")
        self._render()

    def _build_text_panel(self) -> None:
        """Build the (initially hidden) OCR text comparison panel."""
        import difflib

        tr = self._result.text_result
        self._text_panel = tk.Frame(self, bg="#1e1e2e")
        # Note: intentionally NOT packed here — shown/hidden by _toggle_text_panel

        title_bar = tk.Frame(self._text_panel, bg="#313244", pady=3)
        title_bar.pack(fill=tk.X)
        if tr is None:
            status_icon, status_color = "○", "#6c7086"
            title_note = "  (text verification not run — pass verify_text=True to enable)"
        else:
            status_icon = "✓" if tr.passed else "✗"
            status_color = "#a6e3a1" if tr.passed else "#f38ba8"
            title_note = "  All text matches." if tr.passed else "  Text mismatch detected."
        tk.Label(title_bar,
                 text=f"{status_icon}  OCR Text Comparison{title_note}  ·  T = close",
                 bg="#313244", fg=status_color,
                 font=("Helvetica", 10, "bold")).pack(side=tk.LEFT, padx=10)

        if tr is None:
            return

        content = tk.Frame(self._text_panel, bg="#1e1e2e")
        content.pack(fill=tk.BOTH, expand=True)

        txt_cfg: dict = {
            "bg": "#1e1e2e", "fg": "#cdd6f4",
            "font": ("Courier", 10),
            "wrap": tk.NONE, "height": 8,
            "relief": tk.FLAT, "padx": 8, "pady": 4,
            "selectbackground": "#313244",
        }

        exp_frame = tk.Frame(content, bg="#1e1e2e")
        exp_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 4), pady=4)
        tk.Label(exp_frame, text="Expected", bg="#1e1e2e", fg="#89b4fa",
                 font=("Helvetica", 10, "bold")).pack(anchor=tk.W)
        exp_txt = tk.Text(exp_frame, **txt_cfg)
        exp_txt.pack(fill=tk.BOTH, expand=True)

        act_label_fg = "#a6e3a1" if tr.passed else "#f38ba8"
        act_frame = tk.Frame(content, bg="#1e1e2e")
        act_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(4, 8), pady=4)
        tk.Label(act_frame, text="Actual", bg="#1e1e2e", fg=act_label_fg,
                 font=("Helvetica", 10, "bold")).pack(anchor=tk.W)
        act_txt = tk.Text(act_frame, **txt_cfg)
        act_txt.pack(fill=tk.BOTH, expand=True)

        exp_txt.tag_configure("diff", background="#3d1515", foreground="#f38ba8")
        act_txt.tag_configure("diff", background="#153d15", foreground="#a6e3a1")

        exp_lines = tr.expected_text.splitlines()
        act_lines = tr.actual_text.splitlines()
        matcher = difflib.SequenceMatcher(None, exp_lines, act_lines)
        for op, i1, i2, j1, j2 in matcher.get_opcodes():
            if op == "equal":
                for line in exp_lines[i1:i2]:
                    exp_txt.insert(tk.END, line + "\n")
                for line in act_lines[j1:j2]:
                    act_txt.insert(tk.END, line + "\n")
            else:
                for line in exp_lines[i1:i2]:
                    pos = exp_txt.index(f"{tk.END}-1c linestart")
                    exp_txt.insert(tk.END, line + "\n")
                    exp_txt.tag_add("diff", pos, exp_txt.index(f"{tk.END}-1c"))
                for line in act_lines[j1:j2]:
                    pos = act_txt.index(f"{tk.END}-1c linestart")
                    act_txt.insert(tk.END, line + "\n")
                    act_txt.tag_add("diff", pos, act_txt.index(f"{tk.END}-1c"))

        exp_txt.config(state=tk.DISABLED)
        act_txt.config(state=tk.DISABLED)

    def _toggle_text_panel(self) -> None:
        self._show_text_panel = not self._show_text_panel
        if self._show_text_panel:
            # Insert between toolbar and statusbar (statusbar is BOTTOM-packed,
            # so any TOP-packed widget naturally lands above it)
            self._text_panel.pack(fill=tk.X)
            self._text_btn.config(bg="#89b4fa", fg="#1e1e2e")
        else:
            self._text_panel.pack_forget()
            tr = self._result.text_result
            text_badge = "" if tr is None else (" ✓" if tr.passed else " ✗")
            self._text_btn.config(
                text=f"Text Diff  [T]{text_badge}",
                bg="#313244", fg="#cdd6f4",
            )


# ── CLI entry point ──────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visual image comparison viewer")
    p.add_argument("actual",   help="Path to the actual/test image")
    p.add_argument("expected", help="Path to the expected/baseline image")
    p.add_argument("--max-diff-pixels", type=int,   default=0,
                   help="Max allowed differing pixels (default: 0, -1 = disable)")
    p.add_argument("--max-diff-ratio",  type=float, default=0.0,
                   help="Max allowed differing ratio 0–1 (default: 0.0, -1 = disable)")
    p.add_argument("--threshold",       type=float, default=0.1,
                   help="Per-pixel pixelmatch sensitivity 0–1 (default: 0.1)")
    p.add_argument("--align",
                   choices=["none", "phase_correlation", "auto_crop", "ecc", "orb"], default="none",
                   help="Pre-alignment strategy for images with different padding/margins")
    p.add_argument("--max-shift", type=int, default=0, metavar="PX",
                   help="Spatial acceptance range in pixels (default: 0). "
                        "Diff pixels explainable by a shift ≤ PX are not counted as failures. "
                        "Does not modify either image.")
    p.add_argument("--verify-text", action="store_true", default=False,
                   help="Extract text from both images via OCR (Tesseract) and require "
                        "100%% content match. Requires pytesseract + tesseract binary.")
    p.add_argument("--save-diff", metavar="PATH",
                   help="Save the diff image to this path")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    result = compare_images(
        actual=args.actual,
        expected=args.expected,
        max_diff_pixels=args.max_diff_pixels,
        max_diff_ratio=args.max_diff_ratio,
        threshold=args.threshold,
        align=args.align,
        max_shift=args.max_shift,
        verify_text=args.verify_text,
        output_diff=args.save_diff,
    )

    status = "PASSED" if result.passed else "FAILED"
    print(f"{status}  diff_pixels={result.diff_pixels}  "
          f"diff_ratio={result.diff_ratio:.6f}  ({result.diff_percentage:.4f} %)")
    if result.diff_regions:
        print(f"Detected {len(result.diff_regions)} diff region(s):")
        for i, r in enumerate(result.diff_regions, 1):
            print(f"  #{i}  {r}")

    app = ComparisonViewer(
        actual_path=args.actual,
        expected_path=args.expected,
        result=result,
    )
    app.mainloop()


if __name__ == "__main__":
    main()
