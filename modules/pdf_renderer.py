"""
modules/pdf_renderer.py
Render PDF pages to images at 300 or 600 DPI using PyMuPDF (fitz).
Also handles region cropping for full-page vs crop comparison.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Optional

from loguru import logger

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False
    logger.warning("PyMuPDF not installed. PDF rendering will use fallback.")

from PIL import Image


class PDFRenderer:
    """Convert PDF pages to PNG images at configurable DPI."""

    CROP_REGIONS = {
        # Approximate normalized coords (x0, y0, x1, y1) as fraction of page size
        # These are defaults; can be overridden via UI
        "title_block": (0.55, 0.80, 1.00, 1.00),
        "dimension_cluster": (0.10, 0.20, 0.80, 0.75),
        "gdt_region": (0.05, 0.10, 0.70, 0.60),
    }

    def __init__(self, upload_folder: Path, output_folder: Path):
        self.upload_folder = Path(upload_folder)
        self.output_folder = Path(output_folder)
        self.output_folder.mkdir(parents=True, exist_ok=True)

    # ── Public API ─────────────────────────────────────────────────────────

    def render_page(
        self,
        pdf_path: str | Path,
        page_number: int = 0,
        dpi: int = 300,
        output_name: Optional[str] = None,
    ) -> dict:
        """
        Render a single PDF page to PNG.

        Returns:
            {
                "image_path": str,
                "width": int,
                "height": int,
                "dpi": int,
                "page_number": int,
            }
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        if output_name is None:
            output_name = f"{pdf_path.stem}_p{page_number}_dpi{dpi}.png"

        out_path = self.output_folder / "rendered" / output_name
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if PYMUPDF_AVAILABLE:
            return self._render_with_pymupdf(pdf_path, page_number, dpi, out_path)
        else:
            return self._render_fallback(pdf_path, page_number, dpi, out_path)

    def render_all_pages(self, pdf_path: str | Path, dpi: int = 300) -> list[dict]:
        """Render every page of a PDF."""
        pdf_path = Path(pdf_path)
        results = []

        if PYMUPDF_AVAILABLE:
            doc = fitz.open(str(pdf_path))
            page_count = len(doc)
            doc.close()
        else:
            page_count = 1

        for page_num in range(page_count):
            result = self.render_page(pdf_path, page_num, dpi)
            results.append(result)

        return results

    def crop_region(
        self,
        image_path: str | Path,
        region_name: str,
        custom_coords: Optional[tuple] = None,
    ) -> dict:
        """
        Crop a rendered page image to a named region.

        Args:
            image_path: Path to a rendered PNG
            region_name: One of CROP_REGIONS keys
            custom_coords: Optional (x0_frac, y0_frac, x1_frac, y1_frac)

        Returns:
            {
                "image_path": str,
                "width": int,
                "height": int,
                "crop_region": str,
                "crop_coords": str,
            }
        """
        image_path = Path(image_path)
        img = Image.open(image_path)
        W, H = img.size

        coords = custom_coords or self.CROP_REGIONS.get(region_name)
        if coords is None:
            raise ValueError(f"Unknown crop region: {region_name}. Available: {list(self.CROP_REGIONS)}")

        x0_frac, y0_frac, x1_frac, y1_frac = coords
        box = (
            int(x0_frac * W),
            int(y0_frac * H),
            int(x1_frac * W),
            int(y1_frac * H),
        )

        cropped = img.crop(box)

        out_name = image_path.stem + f"_crop_{region_name}.png"
        out_path = image_path.parent / out_name
        cropped.save(str(out_path), "PNG")

        logger.debug(f"Cropped {region_name} → {out_path} ({cropped.size})")

        return {
            "image_path": str(out_path),
            "width": cropped.size[0],
            "height": cropped.size[1],
            "crop_region": region_name,
            "crop_coords": json.dumps(box),
        }

    def get_page_count(self, pdf_path: str | Path) -> int:
        """Return number of pages in PDF."""
        pdf_path = Path(pdf_path)
        if PYMUPDF_AVAILABLE:
            doc = fitz.open(str(pdf_path))
            count = len(doc)
            doc.close()
            return count
        return 1

    def image_to_base64(self, image_path: str | Path) -> str:
        """Return base64-encoded image string (for API payloads)."""
        import base64
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    # ── Private helpers ────────────────────────────────────────────────────

    def _render_with_pymupdf(
        self, pdf_path: Path, page_number: int, dpi: int, out_path: Path
    ) -> dict:
        doc = fitz.open(str(pdf_path))

        if page_number >= len(doc):
            raise IndexError(f"Page {page_number} out of range (doc has {len(doc)} pages)")

        page = doc[page_number]
        zoom = dpi / 72.0  # PDF native is 72 DPI
        matrix = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, alpha=False)

        pix.save(str(out_path))
        doc.close()

        logger.info(f"Rendered page {page_number} at {dpi} DPI → {out_path} ({pix.width}×{pix.height})")

        return {
            "image_path": str(out_path),
            "width": pix.width,
            "height": pix.height,
            "dpi": dpi,
            "page_number": page_number,
        }

    def _render_fallback(
        self, pdf_path: Path, page_number: int, dpi: int, out_path: Path
    ) -> dict:
        """Minimal fallback when PyMuPDF is unavailable."""
        logger.warning("Using fallback renderer (PyMuPDF unavailable)")
        # Create a placeholder image
        img = Image.new("RGB", (2480, 3508), color=(255, 255, 255))
        img.save(str(out_path), "PNG")
        return {
            "image_path": str(out_path),
            "width": 2480,
            "height": 3508,
            "dpi": dpi,
            "page_number": page_number,
        }
