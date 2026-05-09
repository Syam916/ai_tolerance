"""
modules/annotation_engine_v3.py
Annotate PDFs and images with color-coded engineering annotation boxes.

Color scheme:
  dimension  → Blue   #3B82F6  (59, 130, 246)
  tolerance  → Orange #F97316  (249, 115, 22)
  gdt_fcf    → Purple #A855F7  (168, 85, 247)
  datum      → Purple #A855F7  (168, 85, 247)
  needs_review → Red  #EF4444  (239, 68, 68)  dashed
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from loguru import logger

try:
    import fitz  # PyMuPDF
    FITZ_OK = True
except ImportError:
    FITZ_OK = False
    logger.warning("PyMuPDF not available — PDF annotation disabled")

from PIL import Image, ImageDraw, ImageFont

# ─────────────────────────────────────────────────────────────────────────────
# COLOR DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "dimension":    (59,  130, 246),   # blue
    "tolerance":    (249, 115, 22),    # orange
    "gdt_fcf":      (168, 85,  247),   # purple
    "datum":        (168, 85,  247),   # purple
    "needs_review": (239, 68,  68),    # red
}

CATEGORY_LABELS: dict[str, str] = {
    "dimension":    "DIM",
    "tolerance":    "TOL",
    "gdt_fcf":      "GDT",
    "datum":        "DATUM",
    "needs_review": "REVIEW",
}

# PyMuPDF wants RGB 0-1
def _fitz_color(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    return (rgb[0] / 255, rgb[1] / 255, rgb[2] / 255)


# ─────────────────────────────────────────────────────────────────────────────
# PDF ANNOTATION
# ─────────────────────────────────────────────────────────────────────────────

def annotate_pdf(
    input_pdf_path: str | Path,
    items: list[dict],
    output_pdf_path: str | Path,
    page_index: int = 0,
    line_width: float = 1.5,
    add_labels: bool = True,
) -> str:
    """
    Draw colored transparent border rectangles on a PDF page.
    items: list of annotation items with bbox_pdf: {x0,y0,x1,y1} in PDF points.
    Returns output_pdf_path as string.
    """
    if not FITZ_OK:
        raise RuntimeError("PyMuPDF (fitz) required for PDF annotation")

    input_pdf_path = Path(input_pdf_path)
    output_pdf_path = Path(output_pdf_path)
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(input_pdf_path))
    page = doc[page_index]

    for item in items:
        cat = item.get("category", "needs_review")
        bbox = item.get("bbox_pdf", {})
        if not bbox:
            continue
        x0 = bbox.get("x0", 0)
        y0 = bbox.get("y0", 0)
        x1 = bbox.get("x1", 0)
        y1 = bbox.get("y1", 0)
        if x1 <= x0 or y1 <= y0:
            continue

        rect = fitz.Rect(x0, y0, x1, y1)
        rgb = CATEGORY_COLORS_RGB.get(cat, CATEGORY_COLORS_RGB["needs_review"])
        color = _fitz_color(rgb)

        if cat == "needs_review":
            # Draw dashed effect: draw 4 sides with gap simulated by drawing full rect first
            # then draw white inner rect to create visible dash
            shape = page.new_shape()
            # Draw dashed sides by drawing short segments
            _draw_dashed_rect_fitz(shape, rect, color, line_width)
            shape.finish()
            shape.commit()
        else:
            shape = page.new_shape()
            shape.draw_rect(rect)
            shape.finish(color=color, fill=None, width=line_width)
            shape.commit()

        # Add small label
        if add_labels:
            label = CATEGORY_LABELS.get(cat, cat[:3].upper())
            label_pt = fitz.Point(x0, max(0, y0 - 2))
            page.insert_text(
                label_pt,
                label,
                fontsize=5,
                color=color,
            )

    doc.save(str(output_pdf_path), garbage=4, deflate=True)
    doc.close()
    logger.info(f"Annotated PDF → {output_pdf_path}")
    return str(output_pdf_path)


def _draw_dashed_rect_fitz(shape, rect: "fitz.Rect", color, width: float, dash: float = 4):
    """Draw a dashed rectangle by drawing alternating short segments."""
    x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
    step = dash * 2  # total period

    def draw_dashed_h(y, xa, xb):
        x = xa
        on = True
        while x < xb:
            xe = min(x + dash, xb)
            if on:
                shape.draw_line(fitz.Point(x, y), fitz.Point(xe, y))
                shape.finish(color=color, width=width)
            x = xe
            on = not on

    def draw_dashed_v(x, ya, yb):
        y = ya
        on = True
        while y < yb:
            ye = min(y + dash, yb)
            if on:
                shape.draw_line(fitz.Point(x, y), fitz.Point(x, ye))
                shape.finish(color=color, width=width)
            y = ye
            on = not on

    draw_dashed_h(y0, x0, x1)
    draw_dashed_h(y1, x0, x1)
    draw_dashed_v(x0, y0, y1)
    draw_dashed_v(x1, y0, y1)


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE ANNOTATION
# ─────────────────────────────────────────────────────────────────────────────

def annotate_image(
    image_path: str | Path,
    items: list[dict],
    output_image_path: str | Path,
    line_width: int = 2,
    add_labels: bool = True,
    font_size: int = 10,
) -> str:
    """
    Draw colored border rectangles on an image (PNG).
    items: list of annotation items with bbox_image: {x0,y0,x1,y1} in pixels.
    Returns output_image_path as string.
    """
    image_path = Path(image_path)
    output_image_path = Path(output_image_path)
    output_image_path.parent.mkdir(parents=True, exist_ok=True)

    img = Image.open(str(image_path)).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()

    for item in items:
        cat = item.get("category", "needs_review")
        bbox = item.get("bbox_image", {})
        if not bbox:
            continue
        x0 = int(bbox.get("x0", 0))
        y0 = int(bbox.get("y0", 0))
        x1 = int(bbox.get("x1", 0))
        y1 = int(bbox.get("y1", 0))
        if x1 <= x0 or y1 <= y0:
            continue

        rgb = CATEGORY_COLORS_RGB.get(cat, CATEGORY_COLORS_RGB["needs_review"])
        color_full = rgb + (255,)   # opaque border
        color_fill = rgb + (25,)    # very light fill

        if cat == "needs_review":
            _draw_dashed_rect_pil(draw, (x0, y0, x1, y1), color_full, line_width)
        else:
            draw.rectangle([x0, y0, x1, y1], outline=color_full, fill=color_fill, width=line_width)

        # Small label above box
        if add_labels:
            label = CATEGORY_LABELS.get(cat, cat[:3].upper())
            lx = x0
            ly = max(0, y0 - font_size - 2)
            # small label background
            draw.rectangle([lx - 1, ly - 1, lx + font_size * len(label) // 2 + 4, ly + font_size + 1],
                           fill=rgb + (180,))
            draw.text((lx + 1, ly), label, fill=(255, 255, 255, 255), font=font)

    # Composite
    result = Image.alpha_composite(img, overlay).convert("RGB")
    result.save(str(output_image_path), "PNG")
    logger.info(f"Annotated image → {output_image_path}")
    return str(output_image_path)


def _draw_dashed_rect_pil(
    draw: ImageDraw.ImageDraw,
    box: tuple,
    color: tuple,
    width: int,
    dash: int = 6,
) -> None:
    """Draw a dashed rectangle on a PIL ImageDraw."""
    x0, y0, x1, y1 = box

    def dashed_line_h(y, xa, xb):
        x = xa
        on = True
        while x < xb:
            xe = min(x + dash, xb)
            if on:
                draw.line([(x, y), (xe, y)], fill=color, width=width)
            x = xe
            on = not on

    def dashed_line_v(x, ya, yb):
        y = ya
        on = True
        while y < yb:
            ye = min(y + dash, yb)
            if on:
                draw.line([(x, y), (x, ye)], fill=color, width=width)
            y = ye
            on = not on

    dashed_line_h(y0, x0, x1)
    dashed_line_h(y1, x0, x1)
    dashed_line_v(x0, y0, y1)
    dashed_line_v(x1, y0, y1)


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY LEGEND
# ─────────────────────────────────────────────────────────────────────────────

def add_legend_to_image(
    image_path: str | Path,
    output_path: str | Path,
    counts: dict[str, int],
    font_size: int = 14,
) -> str:
    """Add a color legend + counts panel to the bottom of the preview image."""
    img = Image.open(str(image_path)).convert("RGB")
    iw, ih = img.size
    legend_h = 40 + len(CATEGORY_COLORS_RGB) * (font_size + 6)
    legend = Image.new("RGB", (iw, legend_h), (17, 24, 39))
    draw = ImageDraw.Draw(legend)

    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()

    draw.text((10, 8), "LEGEND", fill=(248, 250, 252), font=font)
    y = 30
    for cat, rgb in CATEGORY_COLORS_RGB.items():
        draw.rectangle([10, y, 28, y + font_size], fill=rgb, outline=(255, 255, 255))
        count = counts.get(cat, 0)
        label = f"{CATEGORY_LABELS.get(cat, cat)}  {cat}  ({count})"
        draw.text((34, y), label, fill=(248, 250, 252), font=font)
        y += font_size + 6

    combined = Image.new("RGB", (iw, ih + legend_h))
    combined.paste(img, (0, 0))
    combined.paste(legend, (0, ih))
    combined.save(str(output_path), "PNG")
    return str(output_path)
