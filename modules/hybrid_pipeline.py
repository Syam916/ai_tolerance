"""
modules/hybrid_pipeline.py
Full hybrid annotation pipeline:
  PDF render → YOLO view detection → OCR → VLM classification → rule engine
  → merge → dedup → coordinate mapping → PDF annotation → JSON export
"""
from __future__ import annotations

import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional

from loguru import logger

from modules.ocr_engine import OCREngine, OCRItem
from modules.rule_classifier import RuleClassifier
from modules.deduplicator import deduplicate, merge_source_lists, box_from_dict
from modules.annotation_engine_v3 import annotate_pdf, annotate_image, add_legend_to_image
from modules.json_formatter import format_item, build_output_json, save_json, reset_counters

import re as _re
from modules.prompts import get_annotation_classifier_prompt

# Windows: eager import ensures torch DLLs load at startup, before PaddleOCR
# claims conflicting libuv/MSVC DLL versions ([WinError 127] shm.dll)
try:
    import modules.view_detector_yolo as _vd  # noqa: F401
except Exception:
    pass

try:
    import fitz
    FITZ_OK = True
except ImportError:
    FITZ_OK = False

from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_DPI = 300
YOLO_PADDING = 40          # px to add around each detected view
NON_DRAWING_CLASSES = {"title_block", "bom_table", "notes_area", "revision_strip"}


# ─────────────────────────────────────────────────────────────────────────────
# COORDINATE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _img_to_pdf(ix0, iy0, ix1, iy1, sx: float, sy: float) -> dict:
    """Convert image pixel coordinates to PDF point coordinates (fitz: top-left origin)."""
    return {
        "x0": round(ix0 / sx, 2),
        "y0": round(iy0 / sy, 2),
        "x1": round(ix1 / sx, 2),
        "y1": round(iy1 / sy, 2),
    }


def _local_to_global(lx0, ly0, lx1, ly1, cx0: int, cy0: int) -> tuple:
    """Convert crop-local pixel coordinates to full-page pixel coordinates."""
    return (cx0 + lx0, cy0 + ly0, cx0 + lx1, cy0 + ly1)


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def _pad_box(x0, y0, x1, y1, pad: int, img_w: int, img_h: int) -> tuple:
    return (
        _clamp(x0 - pad, 0, img_w),
        _clamp(y0 - pad, 0, img_h),
        _clamp(x1 + pad, 0, img_w),
        _clamp(y1 + pad, 0, img_h),
    )


# ─────────────────────────────────────────────────────────────────────────────
# REGION / BORDER EXCLUSION (shared by per-view and global rule passes)
# ─────────────────────────────────────────────────────────────────────────────

def _collect_excluded_regions(layout_regions: dict) -> list[tuple]:
    """Pick up title_block / bom / notes / revision_strip rects if present."""
    out = []
    for key in ("title_block", "bom", "notes", "revision_strip"):
        r = layout_regions.get(key)
        if r:
            out.append(r)
    return out


def _point_in_any_rect(cx: float, cy: float, rects: list[tuple]) -> bool:
    for rx0, ry0, rx1, ry1 in rects:
        if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
            return True
    return False


def _is_border_grid_label(text: str, gx0: int, gy0: int, gx1: int, gy1: int,
                          img_w: int, img_h: int, margin: float = 0.06) -> bool:
    """True only for SINGLE-CHARACTER items in the border margin.

    Border grid labels (A/B/C/D row letters, 1/2/3/4 column digits) are
    always exactly one character. Multi-character text — even short dims
    like '23', '7.5', '11.5' — is NEVER filtered by this rule, regardless
    of pixel size or position.
    """
    t = (text or "").strip()
    if len(t) != 1:
        return False
    cx = (gx0 + gx1) / 2
    cy = (gy0 + gy1) / 2
    bx = img_w * margin
    by = img_h * margin
    return cx < bx or cx > (img_w - bx) or cy < by or cy > (img_h - by)


# ─────────────────────────────────────────────────────────────────────────────
# OCR ↔ VLM CROSS-VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def _norm_for_compare(s: str) -> str:
    """Lowercase, strip whitespace and most punctuation for fuzzy compare."""
    if not s:
        return ""
    return _re.sub(r"[\s\u00b0\u2300-\u23ff\W_]+", "", str(s).lower())


def _fuzzy_match(a: str, b: str) -> float:
    """Cheap similarity: substring match or character-overlap ratio."""
    a, b = _norm_for_compare(a), _norm_for_compare(b)
    if not a or not b:
        return 0.0
    if a == b or a in b or b in a:
        return 1.0
    # character-set Jaccard as fallback
    sa, sb = set(a), set(b)
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def _bbox_list(item: dict) -> list[int] | None:
    """Return [x0,y0,x1,y1] from item's bbox_image dict, or None if missing."""
    bb = item.get("bbox_image")
    if not bb:
        return None
    try:
        return [int(bb["x0"]), int(bb["y0"]), int(bb["x1"]), int(bb["y1"])]
    except (KeyError, TypeError, ValueError):
        return None


# GD&T symbol set (mirrors rule_classifier._GDT_SYMBOLS)
_GDT_SYM_CHARS = frozenset("⌖⏊⥽⏥∥⌭⌒◎⊕↗○⌗—⊙⊿△▽◁▷⬡⌀⌂⊥▼")


def _item_is_gdt_symbol(item: dict) -> bool:
    txt = (item.get("raw_text") or "").strip()
    if not txt:
        return False
    # Symbol-only or symbol + Ø
    return (len(txt) <= 3) and any(c in _GDT_SYM_CHARS for c in txt)


def _item_is_fcf_diameter_tol(item: dict) -> bool:
    """Detect Ø0.2 / Ø0.1 style tokens likely inside an FCF."""
    txt = (item.get("raw_text") or "").strip()
    return bool(_re.match(r'^[Øø⌀]\s*\d+\.\d+$', txt))


def _item_is_datum_letter(item: dict) -> bool:
    txt = (item.get("raw_text") or "").strip()
    return item.get("category") == "datum" or (len(txt) == 1 and txt.isalpha() and txt.isupper())


def _assemble_fcf_records(items: list[dict], y_tol: int = 40, x_gap: int = 180) -> list[dict]:
    """Group spatially-adjacent GDT fragments into single gdt_fcf records.

    Strategy: left-to-right scan within a horizontal band (±y_tol). A GDT
    symbol token starts an FCF; subsequent tokens (Ø-tol, datum letters)
    within `x_gap` horizontally are absorbed into it. Fragments absorbed
    are marked `_fcf_consumed=True` and filtered by the caller.
    """
    indexed = []
    for idx, it in enumerate(items):
        bb = _bbox_list(it)
        if bb is None:
            continue
        indexed.append((idx, it, bb))

    # Sort by y then x
    indexed.sort(key=lambda t: ((t[2][1] + t[2][3]) / 2, t[2][0]))

    assembled: list[dict] = []
    for i, (idx_i, it_i, bb_i) in enumerate(indexed):
        if it_i.get("_fcf_consumed") or not _item_is_gdt_symbol(it_i):
            continue
        cy_i = (bb_i[1] + bb_i[3]) / 2
        record_bbox = list(bb_i)
        symbol = (it_i.get("raw_text") or "").strip()
        diameter_modifier = "⌀" in symbol or "Ø" in symbol
        tolerance_value: str | None = None
        datums: list[str] = []
        view_id = it_i.get("view_id")
        it_i["_fcf_consumed"] = True
        # scan right-neighbours
        for j in range(i + 1, len(indexed)):
            idx_j, it_j, bb_j = indexed[j]
            if it_j.get("_fcf_consumed"):
                continue
            cy_j = (bb_j[1] + bb_j[3]) / 2
            if abs(cy_j - cy_i) > y_tol:
                continue
            if bb_j[0] - record_bbox[2] > x_gap:
                break
            # Absorb diameter+tolerance token
            if tolerance_value is None and _item_is_fcf_diameter_tol(it_j):
                txt = (it_j.get("raw_text") or "").strip()
                m = _re.search(r'(\d+\.\d+)', txt)
                if m:
                    tolerance_value = m.group(1)
                diameter_modifier = diameter_modifier or ("Ø" in txt or "⌀" in txt)
                record_bbox = [
                    min(record_bbox[0], bb_j[0]),
                    min(record_bbox[1], bb_j[1]),
                    max(record_bbox[2], bb_j[2]),
                    max(record_bbox[3], bb_j[3]),
                ]
                it_j["_fcf_consumed"] = True
                continue
            # Absorb datum letter
            if _item_is_datum_letter(it_j):
                d = (it_j.get("raw_text") or "").strip()
                if len(d) == 1 and d not in datums:
                    datums.append(d)
                    record_bbox = [
                        min(record_bbox[0], bb_j[0]),
                        min(record_bbox[1], bb_j[1]),
                        max(record_bbox[2], bb_j[2]),
                        max(record_bbox[3], bb_j[3]),
                    ]
                    it_j["_fcf_consumed"] = True
                    continue
            # stop at any unrelated token
            break
        # Only assemble if we actually gathered extra info; otherwise leave
        # the symbol as-is so solitary symbols don't get spuriously merged.
        if tolerance_value is None and not datums:
            it_i["_fcf_consumed"] = False
            continue
        raw_text_parts = [symbol]
        if tolerance_value is not None:
            raw_text_parts.append(f"Ø{tolerance_value}" if diameter_modifier else tolerance_value)
        raw_text_parts.extend(datums)
        raw_text = " ".join(raw_text_parts)
        assembled.append({
            "category": "gdt_fcf",
            "raw_text": raw_text,
            "normalized_text": raw_text,
            "parsed": {
                "symbol": symbol,
                "tolerance": tolerance_value,
                "diameter_modifier": diameter_modifier,
                "datums": datums,
            },
            "bbox_image": {
                "x0": record_bbox[0], "y0": record_bbox[1],
                "x1": record_bbox[2], "y1": record_bbox[3],
            },
            "confidence": 0.92,
            "status": "clear",
            "source": {"ocr": False, "vlm": False, "rule_engine": True, "yolo": False, "fcf_assembler": True},
            "_source": "fcf_assembler",
            "view_id": view_id,
        })
    # Return surviving originals + assembled records
    survivors = [it for it in items if not it.get("_fcf_consumed")]
    # Clean up consumed markers just in case
    for it in survivors:
        it.pop("_fcf_consumed", None)
    return survivors + assembled


def _cross_validate_vlm_items(
    vlm_items: list[dict],
    ocr_items: list,            # list[OCRItem] in LOCAL crop coordinates
    crop_offset: tuple = (0, 0),
    threshold: float = 0.85,
) -> tuple[list[dict], int]:
    """Tag each VLM item as `verification=ocr_confirmed` or `vlm_only`.

    When OCR-confirmed, REPLACE the VLM item's (often zero-area) bbox with the
    OCR item's real bbox shifted to global coords — this fixes the bug where
    VLM items get pinned to the crop's top-left corner (0,0,0,0 → cx0,cy0,cx0,cy0).

    When not confirmed AND the VLM bbox is zero-area, we null it so the
    annotation engine skips drawing (cannot place a zero-area rect).
    """
    cx0, cy0 = crop_offset
    confirmed = 0
    for item in vlm_items:
        raw = item.get("raw_text", "") or ""
        best = 0.0
        best_ocr = None
        for oc in ocr_items:
            ot = getattr(oc, "normalized_text", None) or getattr(oc, "text", "")
            s = _fuzzy_match(raw, ot)
            if s > best:
                best = s
                best_ocr = oc
            if best >= 1.0:
                break

        if best >= threshold and best_ocr is not None:
            # Replace bbox with OCR's real local bbox shifted to global
            lx0, ly0, lx1, ly1 = best_ocr.bbox
            item["bbox_image"] = {
                "x0": int(cx0 + lx0), "y0": int(cy0 + ly0),
                "x1": int(cx0 + lx1), "y1": int(cy0 + ly1),
            }
            item["verification"] = "ocr_confirmed"
            item["verification_score"] = round(best, 3)
            confirmed += 1
        else:
            item["verification"] = "vlm_only"
            item["verification_score"] = round(best, 3)
            # downgrade confidence if VLM was over-confident with no OCR backup
            if isinstance(item.get("confidence"), (int, float)) and item["confidence"] > 0.8:
                item["confidence"] = 0.6
            # If bbox is zero-area and unconfirmed, drop bbox so annotator skips it
            bb = item.get("bbox_image") or {}
            if bb.get("x0", 0) == bb.get("x1", 0) or bb.get("y0", 0) == bb.get("y1", 0):
                item["bbox_image"] = None
                item["verification"] = "unconfirmed_no_bbox"
    return vlm_items, confirmed


# ─────────────────────────────────────────────────────────────────────────────
# VLM HELPER
# ─────────────────────────────────────────────────────────────────────────────

def _run_vlm_on_crop(
    crop_image_path: str,
    crop_id: str,
    crop_box: tuple,
    model_key: str,
    app_config: dict,
) -> list[dict]:
    """
    Send a crop to the VLM with the classification prompt.
    Returns list of raw item dicts (in crop-local coordinates).
    """
    try:
        from modules.models import get_adapter
        adapter = get_adapter(model_key, app_config)
        prompt = get_annotation_classifier_prompt(crop_id)
        logger.debug(f"VLM adapter for {crop_id}: {type(adapter).__name__}")
        result = adapter.infer(crop_image_path, prompt)
        if result.get("error"):
            logger.warning(f"VLM error for {crop_id}: {result['error']}")
            return []
        raw_output = result.get("raw_output", "")
        logger.debug(f"VLM raw_output for {crop_id} ({len(raw_output)} chars): {raw_output[:300]!r}")
        parsed = adapter._safe_json_parse(raw_output)
        if not parsed or "items" not in parsed:
            logger.warning(f"VLM returned no items for {crop_id} — parsed={repr(parsed) if parsed else None}, raw={raw_output[:120]!r}")
            return []

        items = []
        cx0, cy0, cx1, cy1 = crop_box
        for it in parsed.get("items", []):
            cat = it.get("category", "needs_review")
            raw_text = it.get("raw_text", "")
            if not raw_text:
                continue
            # VLM bbox_estimate is local to crop
            be = it.get("bbox_estimate") or {}
            lx0 = int(be.get("x0", 0))
            ly0 = int(be.get("y0", 0))
            lx1 = int(be.get("x1", 0))
            ly1 = int(be.get("y1", 0))
            # Convert to global image coords
            gx0, gy0, gx1, gy1 = _local_to_global(lx0, ly0, lx1, ly1, cx0, cy0)
            items.append({
                "category": cat,
                "raw_text": raw_text,
                "normalized_text": raw_text,
                "parsed": it.get("parsed", {}),
                "bbox_image": {"x0": gx0, "y0": gy0, "x1": gx1, "y1": gy1},
                "confidence": float(it.get("confidence", 0.75)),
                "status": it.get("status", "needs_review"),
                "source": {"ocr": False, "vlm": True, "rule_engine": False, "yolo": False},
                "_source": "vlm",
            })
        return items
    except Exception as exc:
        logger.error(f"VLM inference failed for {crop_id}: {exc}")
        return []


# ─────────────────────────────────────────────────────────────────────────────
# OCR → CLASSIFIED ITEMS
# ─────────────────────────────────────────────────────────────────────────────

def _ocr_items_to_classified(
    ocr_results: list[OCRItem],
    classifier: RuleClassifier,
    crop_offset: tuple = (0, 0),
    scale: tuple = (1.0, 1.0),
) -> list[dict]:
    """
    Run rule classifier on OCR items. Convert local coordinates to global.
    crop_offset: (cx0, cy0) top-left of crop in full image
    scale: unused here since coordinates are already in image pixels
    """
    cx0, cy0 = crop_offset
    classified = []
    for item in ocr_results:
        text = item.normalized_text or item.text
        result = classifier.classify(text)
        if result is None:
            continue
        # Convert local OCR bbox to global image coords
        lx0, ly0, lx1, ly1 = item.bbox
        gx0, gy0, gx1, gy1 = _local_to_global(lx0, ly0, lx1, ly1, cx0, cy0)
        result["bbox_image"] = {"x0": gx0, "y0": gy0, "x1": gx1, "y1": gy1}
        result["source"] = {
            "ocr": True,
            "vlm": False,
            "rule_engine": True,
            "yolo": False,
            "ocr_backend": item.source,
        }
        result["_source"] = item.source
        classified.append(result)
    return classified


# ─────────────────────────────────────────────────────────────────────────────
# YOLO VIEW DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def _detect_views_yolo(
    page_image: Image.Image,
    layout_regions: dict,
    output_dir: Path,
) -> list[dict]:
    """
    Run YOLO view detection. Returns list of view dicts with bbox_px.
    Falls back to full-page body if YOLO unavailable.
    """
    try:
        from modules.view_detector_yolo import detect_drawing_views
        preview_path = output_dir / "yolo_detection_preview.png"
        views = detect_drawing_views(
            page_image, layout_regions,
            preview_path=preview_path,
        )
        if views:
            logger.info(f"YOLO detected {len(views)} views")
            return views
    except Exception as exc:
        logger.warning(f"YOLO detection failed: {exc}")

    # Fallback: use drawing_body region from layout detector
    body = layout_regions.get("drawing_body")
    if body:
        x0, y0, x1, y1 = body
        return [{"bbox_px": (x0, y0, x1, y1), "class_name": "drawing_body", "confidence": 1.0}]

    # Fallback: use full page
    img_w, img_h = page_image.size
    return [{"bbox_px": (0, 0, img_w, img_h), "class_name": "full_page", "confidence": 1.0}]


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE CLASS
# ─────────────────────────────────────────────────────────────────────────────

class HybridExtractionPipeline:
    """
    Full hybrid pipeline for engineering drawing annotation extraction.
    """

    def __init__(
        self,
        app_config: dict,
        model_key: str = "nvidia_llama90b_vision",
        dpi: int = DEFAULT_DPI,
        use_vlm: bool = True,
        use_yolo: bool = True,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ):
        self.config = app_config
        self.model_key = model_key
        self.dpi = dpi
        self.use_vlm = use_vlm
        self.use_yolo = use_yolo
        self._cb = progress_callback
        self._ocr = OCREngine(preferred="paddleocr")
        self._classifier = RuleClassifier()

    def _emit(self, step: str, msg: str, data: Any = None):
        if self._cb:
            self._cb({"step": step, "message": msg, "data": data})
        logger.info(f"[hybrid] {step}: {msg}")

    # ── PUBLIC ────────────────────────────────────────────────────────────────

    def process(
        self,
        pdf_path: str | Path,
        output_dir: str | Path,
        page_index: int = 0,
    ) -> dict:
        """
        Run full pipeline. Returns dict with output file paths + summary.
        """
        pdf_path = Path(pdf_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        reset_counters()

        t_start = time.time()
        stem = pdf_path.stem

        # ── STEP 1: Render PDF page ───────────────────────────────────────────
        self._emit("render", f"Rendering page {page_index} at {self.dpi} DPI")
        render_result = self._render_page(pdf_path, page_index, output_dir)
        page_image_path = Path(render_result["image_path"])
        img_w = render_result["width"]
        img_h = render_result["height"]
        pdf_w = render_result["pdf_width"]
        pdf_h = render_result["pdf_height"]
        sx = img_w / pdf_w  # image px per PDF point
        sy = img_h / pdf_h
        page_image = Image.open(str(page_image_path)).convert("RGB")

        # ── STEP 2: PDF text extraction (always available) ────────────────────
        self._emit("pdf_text", "Extracting PDF text layer")
        pdf_text_items = self._ocr.extract_from_pdf_page(pdf_path, page_index, self.dpi)

        # ── STEP 3: Detect layout regions ─────────────────────────────────────
        self._emit("layout", "Detecting drawing layout regions")
        layout_regions = self._detect_layout(str(pdf_path), page_index)

        # ── STEP 3b: Extract title block fields ───────────────────────────────
        self._emit("title_block", "Extracting title block fields (OCR + VLM crop)")
        title_block_data = self._extract_title_block(
            pdf_text_items, layout_regions, img_w, img_h,
            page_image=page_image, output_dir=output_dir,
            pdf_path=pdf_path, page_index=page_index, sx=sx, sy=sy,
        )

        # ── STEP 4: YOLO view detection ───────────────────────────────────────
        yolo_views: list[dict] = []
        if self.use_yolo:
            self._emit("yolo", "Running YOLO view detection")
            yolo_views = _detect_views_yolo(page_image, layout_regions, output_dir)
        else:
            body = layout_regions.get("drawing_body", (0, 0, img_w, img_h))
            yolo_views = [{"bbox_px": body, "class_name": "drawing_body", "confidence": 1.0}]

        self._emit("yolo", f"Using {len(yolo_views)} view region(s)")

        # ── STEP 5-9: Per-view OCR + VLM + rule classification ────────────────
        all_items: list[dict] = []
        detected_views_meta: list[dict] = []

        # Shared region exclusion set — applies to per-view AND global passes
        _excluded_regions = _collect_excluded_regions(layout_regions)

        def _view_ocr_keep(oc, cx0: int, cy0: int) -> bool:
            """Keep OCR item only if it's outside excluded regions & not a
            border-grid single-character label."""
            lx0, ly0, lx1, ly1 = oc.bbox
            gx0, gy0 = cx0 + lx0, cy0 + ly0
            gx1, gy1 = cx0 + lx1, cy0 + ly1
            gcx = (gx0 + gx1) / 2
            gcy = (gy0 + gy1) / 2
            if _point_in_any_rect(gcx, gcy, _excluded_regions):
                return False
            text = getattr(oc, "normalized_text", None) or getattr(oc, "text", "")
            if _is_border_grid_label(text, gx0, gy0, gx1, gy1, img_w, img_h):
                return False
            return True

        # ── Phase 1: crop + OCR + rule classify (sequential — PaddleOCR not thread-safe)
        _view_phases: list[dict] = []
        for vi, view in enumerate(yolo_views):
            view_id = f"VIEW-{vi + 1:03d}"
            raw_bbox = view.get("bbox_px", (0, 0, img_w, img_h))
            cx0, cy0, cx1, cy1 = _pad_box(*raw_bbox, YOLO_PADDING, img_w, img_h)

            view_meta = {
                "view_id": view_id,
                "view_type": view.get("class_name", "drawing_view"),
                "bbox": {"x0": cx0, "y0": cy0, "x1": cx1, "y1": cy1},
                "confidence": view.get("confidence", 1.0),
            }
            detected_views_meta.append(view_meta)

            self._emit("crop", f"{view_id}: cropping region ({cx0},{cy0})→({cx1},{cy1})")

            crop_img = page_image.crop((cx0, cy0, cx1, cy1))
            crop_path = output_dir / f"crop_{view_id}.png"
            crop_img.save(str(crop_path), "PNG")

            self._emit("ocr", f"{view_id}: running OCR (2× upscale)")
            crop_ocr = self._ocr.extract_from_image(str(crop_path), upscale=2.0)
            if not crop_ocr:
                crop_ocr = self._filter_pdf_text(pdf_text_items, cx0, cy0, cx1, cy1)

            # Drop OCR items that fall inside excluded regions / border grid
            _before = len(crop_ocr)
            crop_ocr = [oc for oc in crop_ocr if _view_ocr_keep(oc, cx0, cy0)]
            _dropped = _before - len(crop_ocr)
            if _dropped:
                self._emit("ocr", f"{view_id}: dropped {_dropped} border/region OCR items")

            rule_items = _ocr_items_to_classified(
                crop_ocr, self._classifier, crop_offset=(cx0, cy0)
            )
            for item in rule_items:
                item["source"]["rule_engine"] = True
                item.setdefault("view_id", view_id)

            _view_phases.append({
                "view_id": view_id,
                "crop_path": str(crop_path),
                "crop_box": (cx0, cy0, cx1, cy1),
                "crop_offset": (cx0, cy0),
                "rule_items": rule_items,
                "crop_ocr": crop_ocr,
            })

        # ── Phase 2: VLM classification — all views in parallel ──────────────
        vlm_results: dict[str, list[dict]] = {vp["view_id"]: [] for vp in _view_phases}
        if self.use_vlm and _view_phases:
            self._emit("vlm", f"Running VLM on {len(_view_phases)} view(s) in parallel")
            def _vlm_task(vp):
                self._emit("vlm", f"{vp['view_id']}: running VLM classification")
                return vp["view_id"], _run_vlm_on_crop(
                    vp["crop_path"], vp["view_id"], vp["crop_box"],
                    self.model_key, self.config,
                )
            with ThreadPoolExecutor(max_workers=len(_view_phases)) as _pool:
                for view_id, items in _pool.map(_vlm_task, _view_phases):
                    for item in items:
                        item.setdefault("view_id", view_id)
                    vlm_results[view_id] = items

        # ── Phase 3: cross-validate VLM with OCR, then merge ─────────────────
        for vp in _view_phases:
            view_id = vp["view_id"]
            rule_items = vp["rule_items"]
            vlm_items = vlm_results.get(view_id, [])
            crop_ocr = vp.get("crop_ocr") or []
            if vlm_items and crop_ocr:
                vlm_items, n_conf = _cross_validate_vlm_items(
                    vlm_items, crop_ocr, crop_offset=vp["crop_offset"],
                )
                self._emit(
                    "validate",
                    f"{view_id}: {n_conf}/{len(vlm_items)} VLM items confirmed by OCR",
                )
            view_items = merge_source_lists(rule_items, vlm_items, [], [])
            for item in view_items:
                item["view_id"] = view_id
            all_items.extend(view_items)

        # ── STEP 10: Global rule pass on full PDF text layer ──────────────────
        # Catches anything YOLO views may have missed
        # Filter out items from title_block, BOM, notes, revision and border zones.
        # NOTE: region_detector exposes keys `title_block`, `bom`, `notes`
        # (not `bom_table` / `notes_area` — previous typo silently disabled filtering).
        self._emit("rule", "Global rule pass on full PDF text layer")
        excluded_regions = []
        for region_key in ("title_block", "bom", "notes", "revision_strip"):
            region = layout_regions.get(region_key)
            if region:
                excluded_regions.append(region)

        def _in_excluded_region(item) -> bool:
            if not excluded_regions:
                return False
            x0, y0, x1, y1 = item.bbox
            cx = (x0 + x1) / 2
            cy = (y0 + y1) / 2
            for rx0, ry0, rx1, ry1 in excluded_regions:
                if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                    return True
            return False

        def _in_border_zone(item) -> bool:
            """Exclude single-character grid labels (A/B/C/D rows, 1/2/3/4 cols)
            at the drawing sheet border. Multi-character dim text never matches."""
            x0, y0, x1, y1 = item.bbox
            text = getattr(item, "normalized_text", None) or getattr(item, "text", "")
            return _is_border_grid_label(text, x0, y0, x1, y1, img_w, img_h)

        drawing_text_items = [it for it in pdf_text_items
                              if not _in_excluded_region(it) and not _in_border_zone(it)]
        self._emit("rule", f"Filtered {len(pdf_text_items) - len(drawing_text_items)} title block / BOM / border items from global pass")

        global_rule_items = _ocr_items_to_classified(
            drawing_text_items, self._classifier, crop_offset=(0, 0)
        )
        for item in global_rule_items:
            item.setdefault("view_id", None)

        # Merge global items with already-found items
        all_items = merge_source_lists(all_items, [], global_rule_items, [])

        # ── STEP 10b: Assemble GDT fragments into Feature Control Frames ─────
        _before = len(all_items)
        all_items = _assemble_fcf_records(all_items)
        _delta = _before - len(all_items)
        if _delta != 0:
            self._emit("fcf", f"FCF assembler: {_before} → {len(all_items)} items (merged {_delta} GDT fragments)")

        # ── STEP 11: Add PDF coordinates ──────────────────────────────────────
        self._emit("coords", "Converting image coordinates to PDF coordinates")
        self._add_pdf_coords(all_items, sx, sy)

        # ── STEP 12: Confidence scoring ───────────────────────────────────────
        self._compute_final_confidence(all_items)

        # ── STEP 13: Annotate PDF ────────────────────────────────────────────
        self._emit("annotate_pdf", "Annotating PDF with colored boxes")
        out_pdf = output_dir / f"{stem}_marked_dimensions_tolerances_gdt.pdf"
        annotate_pdf(str(pdf_path), all_items, str(out_pdf), page_index=page_index)

        # ── STEP 14: Annotate preview image ──────────────────────────────────
        self._emit("annotate_img", "Generating annotated PNG preview")
        out_img_raw = output_dir / f"{stem}_marked_preview_raw.png"
        out_img = output_dir / f"{stem}_marked_preview.png"
        annotate_image(str(page_image_path), all_items, str(out_img_raw))
        counts = self._count_categories(all_items)
        add_legend_to_image(str(out_img_raw), str(out_img), counts)

        # ── STEP 15: Export JSON ──────────────────────────────────────────────
        self._emit("json", "Exporting extraction JSON")
        formatted_items = [
            format_item(item, page_num=page_index + 1, view_id=item.get("view_id"))
            for item in all_items
        ]
        pages_data = [{
            "page": page_index + 1,
            "width": round(pdf_w, 2),
            "height": round(pdf_h, 2),
            "detected_views": detected_views_meta,
            "items": formatted_items,
        }]
        output_json = build_output_json(
            document_name=pdf_path.name,
            page_count=1,
            pages_data=pages_data,
            processing_flags={
                "pdf_text_extraction": True,
                "ocr_used": bool(self._ocr._paddle_ok or self._ocr._easy_ok),
                "yolo_used": self.use_yolo,
                "vlm_used": self.use_vlm,
                "rule_engine_used": True,
            },
            title_block_data=title_block_data,
        )
        out_json = output_dir / f"{stem}_extraction.json"
        save_json(output_json, str(out_json))

        elapsed = round(time.time() - t_start, 1)
        raw_summary = output_json["summary"]
        self._emit("done", f"Done in {elapsed}s — {raw_summary['total_items']} items detected")

        # Build UI-compatible summary (flat count keys expected by frontend)
        ui_summary = {
            "dimensions_count":   raw_summary.get("dimensions_extracted", 0),
            "tolerances_count":   sum(1 for i in formatted_items if i.get("category") == "tolerance"),
            "gdt_fcf_count":      raw_summary.get("gdt_pmi_extracted", 0),
            "datum_count":        sum(1 for i in formatted_items if i.get("category") == "datum"),
            "needs_review_count": raw_summary.get("uncertain_items", 0),
            "total_items":        raw_summary.get("total_items", 0),
        }

        return {
            "annotated_pdf":  str(out_pdf),
            "preview_png":    str(out_img),
            "json_file":      str(out_json),
            "summary":        ui_summary,
            "elapsed_sec":    elapsed,
            "processing_flags": output_json["document_metadata"]["processing_method"],
        }

    # ── PRIVATE HELPERS ───────────────────────────────────────────────────────

    def _render_page(self, pdf_path: Path, page_index: int, output_dir: Path) -> dict:
        if not FITZ_OK:
            raise RuntimeError("PyMuPDF required for PDF rendering")

        doc = fitz.open(str(pdf_path))
        page = doc[page_index]
        pr = page.rect
        pdf_w, pdf_h = pr.width, pr.height
        zoom = self.dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)

        out_path = output_dir / f"page_{page_index}_dpi{self.dpi}.png"
        pix.save(str(out_path))
        doc.close()

        return {
            "image_path": str(out_path),
            "width": pix.width,
            "height": pix.height,
            "dpi": self.dpi,
            "page_number": page_index,
            "pdf_width": pdf_w,
            "pdf_height": pdf_h,
        }

    def _extract_title_block(
        self,
        pdf_text_items: list,
        layout_regions: dict,
        img_w: int,
        img_h: int,
        page_image=None,
        output_dir=None,
        pdf_path=None,
        page_index: int = 0,
        sx: float = 1.0,
        sy: float = 1.0,
    ) -> dict:
        """
        Extract ALL title block fields using:
          A. Crop title block region from page image
          B. Line-level text from PDF (fitz blocks) — correct for text PDFs
          C. Image OCR on the crop + spatial row grouping
          D. VLM on crop if enabled (best accuracy)
          E. Whitelist-based generic KV parser on line-level text
          F. Targeted regex patterns (fixed)
          G. Merge: VLM > targeted > spatial OCR > generic KV
        Returns dict with 'fields' (all KV pairs) + legacy top-level keys.
        """
        from modules.prompts import get_title_block_prompt

        tb_region = layout_regions.get("title_block")

        # ── Determine title block bounding box (image-pixel coords) ──────────
        if tb_region:
            rx0, ry0, rx1, ry1 = [int(v) for v in tb_region]
        else:
            rx0 = int(img_w * 0.60)
            ry0 = int(img_h * 0.62)
            rx1, ry1 = img_w, img_h

        bbox_x0, bbox_y0, bbox_x1, bbox_y1 = rx0, ry0, rx1, ry1
        crop_w = rx1 - rx0

        # ── STEP A: Crop title block from page image ───────────────────────────
        crop_path: str | None = None
        if page_image is not None and output_dir is not None:
            try:
                tb_crop = page_image.crop((rx0, ry0, rx1, ry1))
                crop_path = str(Path(output_dir) / "title_block_crop.png")
                tb_crop.save(crop_path, "PNG")
                self._emit("title_block", f"Title block crop saved ({tb_crop.size})")
            except Exception as e:
                logger.warning(f"Title block crop failed: {e}")

        # ── STEP B: Line-level text from PyMuPDF blocks (text-based PDFs) ─────
        # This gives complete lines (e.g. "PART NUMBER") not word fragments
        pdf_lines: list[str] = []
        spatial_kv: dict = {}
        if pdf_path and FITZ_OK:
            try:
                import fitz
                doc = fitz.open(str(pdf_path))
                page = doc[page_index]
                # Convert image-pixel TB region → PDF points
                clip = fitz.Rect(rx0 / sx, ry0 / sy, rx1 / sx, ry1 / sy)
                blocks = page.get_text("dict", clip=clip).get("blocks", [])
                doc.close()
                for block in blocks:
                    for ln in block.get("lines", []):
                        line_text = " ".join(
                            sp.get("text", "") for sp in ln.get("spans", [])
                        ).strip()
                        if line_text:
                            pdf_lines.append(line_text)
                self._emit("title_block", f"PDF block text: {len(pdf_lines)} lines")
                # Build KV from consecutive label/value lines
                i = 0
                while i < len(pdf_lines):
                    label = pdf_lines[i].strip()
                    # "LABEL: value" on same line
                    m = _re.match(r'^([A-Z][A-Za-z\s/&]{2,35})\s*[:\-]\s*(.{2,})$', label)
                    if m:
                        k = _re.sub(r'\s+', '_', m.group(1).lower())
                        k = _re.sub(r'[^a-z0-9_]', '', k)[:40]
                        if k:
                            spatial_kv[k] = m.group(2).strip()
                        i += 1
                        continue
                    # All-caps label → next line is value
                    if _re.match(r'^[A-Z][A-Z0-9\s/&]{2,35}$', label) and i + 1 < len(pdf_lines):
                        nxt = pdf_lines[i + 1].strip()
                        # Value must not itself look like a bare all-caps label
                        if nxt and not _re.match(r'^[A-Z][A-Z\s/]{3,35}$', nxt):
                            k = _re.sub(r'\s+', '_', label.lower())
                            k = _re.sub(r'[^a-z0-9_]', '', k)[:40]
                            if k:
                                spatial_kv[k] = nxt
                    i += 1
            except Exception as e:
                logger.warning(f"PDF block extraction failed: {e}")

        # ── STEP C: Image OCR on the crop + spatial row grouping ──────────────
        ocr_items_raw = []
        ocr_line_texts: list[str] = []
        if crop_path:
            try:
                ocr_items_raw = self._ocr.extract_from_image(crop_path)
                # Sort: top-to-bottom then left-to-right
                ocr_items_raw.sort(key=lambda it: (it.bbox[1] // 20, it.bbox[0]))
                # Spatial row grouping → identify label col (left) & value col (right)
                rows: list[dict] = []
                for it in ocr_items_raw:
                    cy = (it.bbox[1] + it.bbox[3]) / 2
                    placed = False
                    for row in rows:
                        if abs(cy - row["cy"]) <= 20:
                            row["items"].append(it)
                            n = len(row["items"])
                            row["cy"] = (row["cy"] * (n - 1) + cy) / n
                            placed = True
                            break
                    if not placed:
                        rows.append({"cy": cy, "items": [it]})
                # Sort items within each row by x
                for row in rows:
                    row["items"].sort(key=lambda it: it.bbox[0])
                # Label column = left half; value column = right half
                mid_x = crop_w * 0.42
                _SKIP_ALONE = _re.compile(r'^[\d]{1,2}$|^[:\-\|]$')
                for row in rows:
                    items = row["items"]
                    left  = [it for it in items if (it.bbox[0] + it.bbox[2]) / 2 < mid_x]
                    right = [it for it in items if (it.bbox[0] + it.bbox[2]) / 2 >= mid_x]
                    left_txt  = " ".join(it.normalized_text.strip() for it in left  if it.normalized_text.strip()).strip()
                    right_txt = " ".join(it.normalized_text.strip() for it in right if it.normalized_text.strip()).strip()
                    if left_txt:
                        ocr_line_texts.append(left_txt)
                    if right_txt and right_txt != left_txt:
                        ocr_line_texts.append(right_txt)
                    if left_txt and right_txt and len(right_txt) >= 2 and not _SKIP_ALONE.match(right_txt):
                        k = _re.sub(r'\s+', '_', left_txt.lower().strip(':-'))
                        k = _re.sub(r'[^a-z0-9_]', '', k)[:40]
                        if k and len(k) > 2:
                            spatial_kv.setdefault(k, right_txt)
                self._emit("title_block", f"OCR spatial rows: {len(rows)}, KV pairs: {len(spatial_kv)}")
            except Exception as e:
                logger.warning(f"Title block OCR/spatial failed: {e}")

        # Build merged full_text from best available source (lines first)
        # Prefer PDF lines (complete); fall back to OCR line texts
        best_lines = pdf_lines if pdf_lines else ocr_line_texts
        full_text = "\n".join(best_lines)

        # ── STEP D: VLM extraction (best accuracy, if enabled) ─────────────────
        vlm_fields: dict = {}
        if self.use_vlm and crop_path:
            try:
                self._emit("title_block", "Running VLM on title block crop")
                from modules.models import get_adapter
                adapter = get_adapter(self.model_key, self.config)
                prompt = get_title_block_prompt()
                result = adapter.infer(crop_path, prompt)
                raw_out = result.get("raw_output", "")
                if result.get("error"):
                    logger.warning(f"VLM title block API error: {result['error']}")
                logger.debug(f"VLM title block raw_out ({len(raw_out)} chars): {raw_out[:300]!r}")
                if raw_out and not result.get("error"):
                    import json as _json
                    clean = _re.sub(r'```(?:json)?\s*', '', raw_out).strip().strip('`').strip()
                    # Robust extract: find first JSON object even if model adds preamble
                    _s, _e = clean.find('{'), clean.rfind('}')
                    if _s != -1 and _e > _s:
                        clean = clean[_s:_e + 1]
                    parsed = _json.loads(clean)
                    vlm_fields = {k: v for k, v in parsed.get("fields", {}).items() if v not in (None, "null", "")}
                    raw_lines = parsed.get("raw_text_lines", [])
                    if raw_lines and not best_lines:
                        best_lines = raw_lines
                        full_text = "\n".join(best_lines)
                    self._emit("title_block", f"VLM extracted {len(vlm_fields)} fields")
            except Exception as e:
                logger.warning(f"VLM title block extraction failed: {e}")

        # ── STEP E: Whitelist-based generic KV parser on line-level text ───────
        # Only create KV pairs when the label is a known title block label word
        _KNOWN_LABEL_WORDS = {
            "part", "drawing", "dwg", "description", "title", "revision", "rev",
            "material", "drawn", "checked", "approved", "scale", "sheet", "units",
            "weight", "mass", "volume", "tolerance", "company", "organisation",
            "finish", "treatment", "hardness", "standard", "inspection", "release",
            "status", "ecn", "date", "supplier", "prototype", "proto",
        }
        whitelist_kv: dict = {}
        lines_for_kv = [t.strip() for t in best_lines if t.strip()]
        for i, line in enumerate(lines_for_kv):
            # "LABEL: VALUE" on same line — only if first word is a known label
            m = _re.match(r'^([A-Za-z][A-Za-z\s/&]{2,40})\s*[:\-]\s*(.{2,})$', line)
            if m:
                first_word = m.group(1).split()[0].lower()
                if first_word in _KNOWN_LABEL_WORDS:
                    k = _re.sub(r'\s+', '_', m.group(1).strip().lower())
                    k = _re.sub(r'[^a-z0-9_]', '', k)[:40]
                    val = m.group(2).strip()
                    if k and val and len(val) < 120:
                        whitelist_kv[k] = val
            # All-caps LABEL on its own line → value is next line
            elif i + 1 < len(lines_for_kv) and _re.match(r'^[A-Z][A-Z0-9\s/&]{2,35}$', line):
                nxt = lines_for_kv[i + 1].strip()
                first_word = line.split()[0].lower()
                if first_word in _KNOWN_LABEL_WORDS and nxt and not _re.match(r'^[A-Z][A-Z\s/]{3,35}$', nxt):
                    k = _re.sub(r'\s+', '_', line.strip().lower())
                    k = _re.sub(r'[^a-z0-9_]', '', k)[:40]
                    if k:
                        whitelist_kv.setdefault(k, nxt)

        # ── STEP F: Targeted regex patterns (all fixed — no n[ou] bug) ─────────
        def _find(patterns: list[str]) -> str | None:
            for pat in patterns:
                m = _re.search(pat, full_text, _re.IGNORECASE | _re.MULTILINE)
                if m:
                    val = (m.group(1) if m.lastindex else m.group(0)).strip()
                    return val if len(val) >= 2 else None
            return None

        targeted = {
            "part_number": _find([
                r'\bpart\s+number\s*[:\-\n]\s*([A-Z0-9][A-Z0-9\-_/\.]{2,})',
                r'\bpart\s+no\.?\s*[:\-\n]\s*([A-Z0-9][A-Z0-9\-_/\.]{2,})',
                r'\bp\.?n\.?\s*[:\-]\s*([A-Z0-9][A-Z0-9\-_/\.]{2,})',
            ]),
            "drawing_number": _find([
                r'\b(?:drawing|dwg)\.?\s+n(?:umber|o)\.?\s*[:\-\n]\s*([A-Z0-9][A-Z0-9\-_/\.]{2,})',
            ]),
            "description": _find([
                r'\bdescription\s*[:\-\n]\s*([A-Z0-9][^\n]{2,60})',
                r'\btitle\s*[:\-\n]\s*([A-Z0-9][^\n]{2,60})',
            ]),
            "revision": _find([
                r'\brev(?:ision)?\s*[:\-\n]\s*([A-Z0-9]{1,5})\b',
            ]),
            "material": _find([
                r'\bmaterial\s+standard\s*[:\-\n]\s*([A-Z0-9][^\n]{1,40})',
                r'\bmaterial\s*[:\-\n]\s*([A-Z0-9][^\n]{1,40})',
            ]),
            "material_standard": _find([
                r'\bmaterial\s+standard\s*[:\-\n]\s*([A-Z0-9][^\n]{1,30})',
            ]),
            "drawn_by": _find([
                r'\bdrawn\s*(?:by)?\s*[:\-\n]\s*([A-Z]{1,10})\b',
            ]),
            "drawn_date": _find([
                r'\bdrawn[^\n]{0,20}?(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})',
            ]),
            "checked_by": _find([
                r'\bchecked\s*(?:by)?\s*[:\-\n]\s*([A-Z]{1,10})\b',
            ]),
            "checked_date": _find([
                r'\bchecked[^\n]{0,20}?(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})',
            ]),
            "approved_by": _find([
                r'\bapproved\s*(?:by)?\s*[:\-\n]\s*([A-Z]{1,10})\b',
            ]),
            "approved_date": _find([
                r'\bapproved[^\n]{0,20}?(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})',
            ]),
            "scale": _find([
                r'\bscale\s*[:\-\n]\s*([0-9]+\s*:\s*[0-9]+|NTS|NONE|1\s*:\s*[0-9]+)',
                r'\b(NTS)\b',
            ]),
            "sheet_number": _find([
                r'\bsheet\s+no\.?\s*[:\-\n]\s*([0-9]+\s*(?:of|/)\s*[0-9]+)',
                r'\bsheet\s*[:\-\n]\s*([0-9]+\s*(?:of|/)\s*[0-9]+)',
            ]),
            "sheet_size": _find([
                r'\bsheet\s+size\s*[:\-\n]\s*(A[0-4]|B|C|D|E)',
                r'\bsheet\s*[:\-\n]\s*(A[0-4])\b',
                r'\b(A[0-4])\b',
            ]),
            "units": _find([
                r'\ball\s+dim(?:ension)?s?\s+(?:are\s+)?in\s+(MM|INCH|IN)\b',
                r'\bunits?\s*[:\-\n]\s*(MM|INCH|IN|MILLIMETRE)\b',
            ]),
            "weight": _find([
                r'\bweight\s*[:\-\n]\s*([\d\.,]+\s*(?:kg|g|Kg|KG|lbs?))',
                r'\b([\d\.,]+\s*kg)\b',
            ]),
            "volume": _find([
                r'\bvolume\s*[:\-\n]\s*([\d\.,]+\s*mm\^?3)',
                r'\b([\d\.,]+\s*mm\^?3)\b',
            ]),
            "tolerance_general": _find([
                r'\btolerance\s+unless\s+specified[:\-\n\s]{0,5}([^\n]{5,80})',
                r'\bunless\s+specified[:\-\n\s]{0,5}([^\n]{5,80})',
                r'\bgeneral\s+tolerance[:\-\n\s]{0,5}([^\n]{3,60})',
            ]),
            "release_status": _find([
                r'\brelease\s+status\s*[:\-\n]\s*([^\n]{2,40})',
                r'\b(PROTO\s+RELEASE|PRODUCTION\s+RELEASE|RELEASED)\b',
            ]),
            "dimension_units_note": _find([
                r'\ball\s+dim(?:ension)?s?\s+(?:are\s+)?in\s+MM\b[^\n]{0,60}',
                r'\b(ALL\s+DIMS?\s+(?:ARE\s+)?IN\s+MM[^\n]{0,50})',
            ]),
            "company": _find([
                r'\b(?:company|organisation|powered\s+by|manufactured\s+by)\s*[:\-\n]\s*([^\n]{2,50})',
            ]),
            "inspection_flag": _find([
                r'\binspection\s+flag\s*[:\-\n]\s*([^\n]{5,120})',
                r'\b(item[^\n]{0,60}inspection\s+plan[^\n]{0,60})',
            ]),
        }
        targeted = {k: v for k, v in targeted.items() if v is not None}

        # ── STEP G: Merge all sources (VLM > targeted > spatial > whitelist) ──
        fields: dict = {}
        fields.update(whitelist_kv)  # lowest: generic whitelist KV
        fields.update(spatial_kv)   # medium-low: spatial row grouping
        fields.update(targeted)      # medium: targeted regex
        fields.update(vlm_fields)    # highest: VLM

        # Clean: remove null/empty/1-char values and internal keys
        fields = {
            k: v for k, v in fields.items()
            if v not in (None, "", "null", "NULL")
            and len(str(v)) >= 2
            and not k.startswith("_")
        }

        # Store raw lines for debugging (private key, not shown in UI)
        fields["_raw_text_lines"] = best_lines

        self._emit("title_block", f"Title block extraction complete: {len(fields)} fields found")
        logger.debug(f"Title block fields: {list(fields.keys())}")

        return {
            "fields":         fields,
            "part_number":    fields.get("part_number"),
            "drawing_number": fields.get("drawing_number") or fields.get("part_number"),
            "revision":       fields.get("revision"),
            "material":       fields.get("material"),
            "units":          fields.get("units", "mm"),
            "scale":          fields.get("scale"),
            "sheet_number":   fields.get("sheet_number"),
            "status":         "extracted" if fields else "not_found",
            "bbox_x0": bbox_x0,
            "bbox_y0": bbox_y0,
            "bbox_x1": bbox_x1,
            "bbox_y1": bbox_y1,
        }

    def _detect_layout(self, pdf_path: str, page_index: int) -> dict:
        try:
            from region_detector import RegionDetector
            rd = RegionDetector(pdf_path, page_index, self.dpi)
            return rd.detect()
        except Exception as exc:
            logger.warning(f"RegionDetector failed: {exc}")
            return {"drawing_body": None}

    def _filter_pdf_text(
        self,
        items: list[OCRItem],
        cx0: int, cy0: int, cx1: int, cy1: int,
    ) -> list[OCRItem]:
        """Return OCR items whose bbox centre lies inside the crop box."""
        result = []
        for it in items:
            x0, y0, x1, y1 = it.bbox
            cx = (x0 + x1) / 2
            cy = (y0 + y1) / 2
            if cx0 <= cx <= cx1 and cy0 <= cy <= cy1:
                # Convert to local coordinates
                local_item = OCRItem(
                    text=it.text,
                    bbox=[x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0],
                    confidence=it.confidence,
                    source=it.source,
                )
                result.append(local_item)
        return result

    def _add_pdf_coords(self, items: list[dict], sx: float, sy: float):
        """Add bbox_pdf to every item based on its bbox_image."""
        for item in items:
            bi = item.get("bbox_image", {})
            if bi:
                item["bbox_pdf"] = _img_to_pdf(
                    bi.get("x0", 0), bi.get("y0", 0),
                    bi.get("x1", 0), bi.get("y1", 0),
                    sx, sy,
                )

    def _compute_final_confidence(self, items: list[dict]):
        """
        Combine source signals into final confidence.
        formula: 0.40*OCR + 0.30*VLM + 0.20*rule + 0.10*YOLO
        """
        for item in items:
            src = item.get("source", {})
            ocr_conf  = 0.40 if src.get("ocr") else 0.0
            vlm_conf  = 0.30 if src.get("vlm") else 0.0
            rule_conf = 0.20 if src.get("rule_engine") else 0.0
            yolo_conf = 0.10 if src.get("yolo") else 0.0
            base = item.get("confidence", 0.5)
            # Only override if multiple sources corroborate
            if (ocr_conf + vlm_conf + rule_conf + yolo_conf) > 0:
                combined = ocr_conf + vlm_conf + rule_conf + yolo_conf
                item["confidence"] = round(min(1.0, max(base, combined)), 4)

    def _count_categories(self, items: list[dict]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in items:
            cat = item.get("category", "needs_review")
            counts[cat] = counts.get(cat, 0) + 1
        return counts
