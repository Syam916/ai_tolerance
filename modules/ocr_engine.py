"""
modules/ocr_engine.py
OCR engine with PaddleOCR / EasyOCR / PyMuPDF text-extraction fallback.
Includes engineering symbol normalisation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from loguru import logger


# ─────────────────────────────────────────────────────────────────────────────
# SYMBOL NORMALISATION
# ─────────────────────────────────────────────────────────────────────────────

_SYMBOL_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r'\b(?:phi|PHI|Phi)\s*(\d)', re.IGNORECASE), r'Ø\1'),
    (re.compile(r'\b(?:dia|DIA|Dia)\s*(\d)', re.IGNORECASE), r'Ø\1'),
    # OCR reads Ø as O or 0 in front of a decimal number  e.g. "O6.2" → "Ø6.2"
    (re.compile(r'(?<!\w)[O0](\d+\.\d+)(?!\w)'), r'Ø\1'),
    # perp / pos word forms inside possible GD&T text
    (re.compile(r'\bperp\b', re.IGNORECASE), '⊥'),
    (re.compile(r'\bpos\b', re.IGNORECASE), '⌖'),
    (re.compile(r'\bflatness\b', re.IGNORECASE), '⏥'),
    (re.compile(r'\bparallelism\b', re.IGNORECASE), '∥'),
    (re.compile(r'\bperpendicularity\b', re.IGNORECASE), '⊥'),
    (re.compile(r'\bposition\b', re.IGNORECASE), '⌖'),
    (re.compile(r'\bcylindricity\b', re.IGNORECASE), '⌭'),
    (re.compile(r'\bcircularity\b', re.IGNORECASE), '○'),
    (re.compile(r'\bstraightness\b', re.IGNORECASE), '—'),
]


def normalize_symbols(text: str) -> str:
    """Normalise common OCR symbol mis-reads to engineering symbols."""
    for pattern, replacement in _SYMBOL_RULES:
        text = pattern.sub(replacement, text)
    return text


# ─────────────────────────────────────────────────────────────────────────────
# DATA CLASS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class OCRItem:
    text: str
    bbox: list                # [x0, y0, x1, y1] in image pixels
    confidence: float
    source: str = "ocr"       # "paddleocr" | "easyocr" | "pymupdf"
    normalized_text: str = field(default="", init=False)

    def __post_init__(self):
        self.normalized_text = normalize_symbols(self.text)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "normalized_text": self.normalized_text,
            "bbox": self.bbox,
            "confidence": round(self.confidence, 4),
            "source": self.source,
        }


# ─────────────────────────────────────────────────────────────────────────────
# OCR ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class OCREngine:
    """
    Multi-backend OCR engine.
    Priority: PaddleOCR → EasyOCR → PyMuPDF word extraction (fallback).
    """

    def __init__(self, preferred: str = "paddleocr"):
        self.preferred = preferred
        self._paddle_model = None
        self._easy_model = None
        self._paddle_ok: Optional[bool] = None
        self._easy_ok: Optional[bool] = None

    # ── initialisation (lazy) ─────────────────────────────────────────────────

    def _init_paddle(self) -> bool:
        if self._paddle_ok is not None:
            return self._paddle_ok
        try:
            from paddleocr import PaddleOCR  # type: ignore
            # Aggressive thresholds tuned for thin CAD annotation text:
            #  - det_db_thresh: lower → detect fainter strokes (default 0.3)
            #  - det_db_box_thresh: lower → keep more candidate boxes
            #  - det_db_unclip_ratio: higher → expand detection regions
            #  - drop_score: lower → keep low-confidence recognitions for review
            cad_kwargs = dict(
                use_angle_cls=True,
                lang="en",
                show_log=False,
                det_db_thresh=0.1,
                det_db_box_thresh=0.4,
                det_db_unclip_ratio=2.0,
                drop_score=0.3,
            )
            try:
                self._paddle_model = PaddleOCR(**cad_kwargs)
                logger.info("PaddleOCR initialised (CAD-tuned thresholds)")
            except TypeError as kwexc:
                logger.warning(f"PaddleOCR rejected CAD kwargs ({kwexc}); falling back to defaults")
                self._paddle_model = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
                logger.info("PaddleOCR initialised (defaults)")
            self._paddle_ok = True
        except Exception as exc:
            logger.warning(f"PaddleOCR not available: {exc}")
            self._paddle_ok = False
        return self._paddle_ok

    def _init_easy(self) -> bool:
        if self._easy_ok is not None:
            return self._easy_ok
        try:
            import easyocr  # type: ignore
            self._easy_model = easyocr.Reader(["en"], verbose=False)
            logger.info("EasyOCR initialised")
            self._easy_ok = True
        except Exception as exc:
            logger.warning(f"EasyOCR not available: {exc}")
            self._easy_ok = False
        return self._easy_ok

    # ── public API ────────────────────────────────────────────────────────────

    def extract_from_image(
        self,
        image_path: str | Path,
        upscale: float = 1.0,
    ) -> list[OCRItem]:
        """Run OCR on an image file, return list of OCRItem.

        If `upscale > 1.0`, the image is enlarged before OCR (helps recognise
        small CAD annotation text). Bounding boxes are scaled back to original
        coordinate space.
        """
        image_path = str(image_path)

        ocr_path = image_path
        tmp_path: str | None = None
        if upscale and upscale > 1.0:
            try:
                from PIL import Image
                import tempfile
                img = Image.open(image_path)
                w, h = img.size
                new_size = (int(w * upscale), int(h * upscale))
                up = img.resize(new_size, Image.LANCZOS)
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    tmp_path = tmp.name
                up.save(tmp_path, "PNG")
                ocr_path = tmp_path
            except Exception as exc:
                logger.warning(f"Upscale failed ({exc}); using original image")
                ocr_path = image_path

        try:
            results: list[OCRItem] = []
            if self.preferred == "paddleocr" and self._init_paddle():
                results = self._run_paddle(ocr_path)
            if not results and self._init_easy():
                results = self._run_easy(ocr_path)
        finally:
            if tmp_path:
                try:
                    import os
                    os.unlink(tmp_path)
                except OSError:
                    pass

        # Scale bboxes back to original coordinate space
        if upscale and upscale > 1.0 and results:
            inv = 1.0 / upscale
            for it in results:
                it.bbox = [int(c * inv) for c in it.bbox]

        if not results:
            logger.warning("No image OCR available — returning empty list")
        return results

    def extract_from_pdf_page(
        self,
        pdf_path: str | Path,
        page_index: int = 0,
        dpi: int = 300,
    ) -> list[OCRItem]:
        """
        Extract word-level text + bounding boxes from PDF using PyMuPDF.
        This is the reliable fallback that always works.
        Returns coordinates in image-pixel space at the given DPI.
        """
        import fitz  # PyMuPDF

        pdf_path = str(pdf_path)
        doc = fitz.open(pdf_path)
        page = doc[page_index]
        pr = page.rect
        pw, ph = pr.width, pr.height
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img_w, img_h = pix.width, pix.height
        sx = img_w / pw
        sy = img_h / ph

        items: list[OCRItem] = []
        words = page.get_text("words")
        for w in words:
            x0, y0, x1, y1, text = w[0], w[1], w[2], w[3], w[4]
            text = str(text).strip()
            if not text:
                continue
            bbox = [int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)]
            items.append(OCRItem(text=text, bbox=bbox, confidence=1.0, source="pymupdf"))

        doc.close()
        logger.debug(f"PyMuPDF extracted {len(items)} words from page {page_index}")
        return items

    def extract_from_image_region(
        self,
        image_path: str | Path,
        crop_box: tuple,  # (x0, y0, x1, y1) in image pixels
    ) -> list[OCRItem]:
        """
        Extract OCR from a cropped region of an image.
        Returns coordinates in LOCAL crop space.
        """
        from PIL import Image

        img = Image.open(str(image_path))
        x0, y0, x1, y1 = int(crop_box[0]), int(crop_box[1]), int(crop_box[2]), int(crop_box[3])
        crop = img.crop((x0, y0, x1, y1))

        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
            crop.save(tmp_path, "PNG")
        try:
            results = self.extract_from_image(tmp_path)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        return results

    # ── backends ──────────────────────────────────────────────────────────────

    def _run_paddle(self, image_path: str) -> list[OCRItem]:
        try:
            raw = self._paddle_model.ocr(image_path, cls=True)
            if not raw or not raw[0]:
                return []
            items = []
            for line in raw[0]:
                if not line:
                    continue
                pts, (text, conf) = line
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                bbox = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
                items.append(OCRItem(text=text, bbox=bbox, confidence=float(conf), source="paddleocr"))
            logger.debug(f"PaddleOCR: {len(items)} items")
            return items
        except Exception as exc:
            logger.error(f"PaddleOCR inference error: {exc}")
            return []

    def _run_easy(self, image_path: str) -> list[OCRItem]:
        try:
            raw = self._easy_model.readtext(image_path, detail=1)
            items = []
            for pts, text, conf in raw:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                bbox = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
                items.append(OCRItem(text=text, bbox=bbox, confidence=float(conf), source="easyocr"))
            logger.debug(f"EasyOCR: {len(items)} items")
            return items
        except Exception as exc:
            logger.error(f"EasyOCR inference error: {exc}")
            return []
