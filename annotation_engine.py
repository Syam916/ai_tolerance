"""
Annotation Engine — YOLO-style bounding box overlay for engineering drawing extractions
========================================================================================

This module takes extraction results (from LLaMA 3 90B or any vision model)
and draws color-coded bounding boxes on the drawing image, similar to YOLO
object detection output.

Usage:
    from annotation_engine import AnnotationEngine

    engine = AnnotationEngine(pdf_path="drawing.pdf", page_index=0, dpi=300)
    results = engine.annotate_all(extraction_results, output_folder="./annotations")

    # Or annotate a single category:
    engine.annotate_category("dimensions", dimensions_data, output_folder="./annotations")

Each category gets its own color:
    - Title Block  → Blue
    - Dimensions   → Red
    - GD&T / PMI   → Orange
    - BOM          → Purple
    - Notes        → Cyan

Output:
    <output_folder>/
        annotated_all.png           ← all detections combined
        annotated_dimensions.png    ← only dimension detections
        annotated_title_block.png   ← only title block detections
        annotated_gdt.png           ← only GD&T detections
        annotated_bom.png           ← only BOM detections
        annotated_notes.png         ← only note detections
        detection_manifest.json     ← metadata for all detections
"""

import json
import os
import re
import io
import copy
from pathlib import Path
from typing import Any, Optional
import fitz
import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont


# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY COLORS  (RGB tuples for PIL)
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_COLORS = {
    "title_block": {
        "box":        (59, 130, 246),     # blue
        "fill":       None,
        "label_bg":   (59, 130, 246, 220),
        "label_text": (255, 255, 255),
        "display":    "Title Block",
    },
    "dimensions": {
        "box":        (239, 68, 68),      # red — matches reference image
        "fill":       None,
        "label_bg":   (239, 68, 68, 220),
        "label_text": (255, 255, 255),
        "display":    "Dimensions",
    },
    "gdt": {
        "box":        (249, 115, 22),     # orange
        "fill":       None,
        "label_bg":   (249, 115, 22, 220),
        "label_text": (255, 255, 255),
        "display":    "GD&T / PMI",
    },
    "bom": {
        "box":        (168, 85, 247),     # purple
        "fill":       None,
        "label_bg":   (168, 85, 247, 220),
        "label_text": (255, 255, 255),
        "display":    "BOM",
    },
    "notes": {
        "box":        (14, 165, 233),     # sky blue
        "fill":       None,
        "label_bg":   (14, 165, 233, 220),
        "label_text": (255, 255, 255),
        "display":    "Notes",
    },
    "surface_finish": {
        "box":        (34, 197, 94),      # green
        "fill":       None,
        "label_bg":   (34, 197, 94, 220),
        "label_text": (255, 255, 255),
        "display":    "Surface Finish",
    },
    "weld_symbols": {
        "box":        (234, 179, 8),      # yellow
        "fill":       None,
        "label_bg":   (234, 179, 8, 220),
        "label_text": (0, 0, 0),
        "display":    "Weld Symbols",
    },
}

DEFAULT_COLOR = {
    "box":        (100, 116, 139),
    "fill":       (100, 116, 139, 30),
    "label_bg":   (100, 116, 139, 200),
    "label_text": (255, 255, 255),
    "display":    "Other",
}

# Box drawing config
BOX_THICKNESS = 3
LABEL_FONT_SIZE = 14
LABEL_PADDING = 4
MIN_BOX_SIZE = 8          # ignore detections smaller than this in pixels
EXPAND_PX = 6             # expand each detection box by N pixels for visibility



# ─────────────────────────────────────────────────────────────────────────────
# REGION PRIORS + MATCHING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

NUMERIC_EQUIVALENT_MAP = {
    "1": ["1", "1.0", "1.00"],
    "1.0": ["1", "1.0", "1.00"],
    "1.00": ["1", "1.0", "1.00"],
    "10": ["10", "10.0", "10.00"],
    "10.0": ["10", "10.0", "10.00"],
    "10.00": ["10", "10.0", "10.00"],
}

from dataclasses import dataclass
import fitz
import math

@dataclass
class LayoutRegion:
    name: str
    rect_pts: tuple  # (x0, y0, x1, y1) in PDF points
    score: float


def rect_area_xy(rect):
    x0, y0, x1, y1 = rect
    return max(0, x1 - x0) * max(0, y1 - y0)


def union_rects_xy(rects):
    if not rects:
        return None
    x0 = min(r[0] for r in rects)
    y0 = min(r[1] for r in rects)
    x1 = max(r[2] for r in rects)
    y1 = max(r[3] for r in rects)
    return (x0, y0, x1, y1)


def expand_rect_xy(rect, pad, max_w=None, max_h=None):
    x0, y0, x1, y1 = rect
    x0 -= pad
    y0 -= pad
    x1 += pad
    y1 += pad
    if max_w is not None:
        x0 = max(0, x0)
        x1 = min(max_w, x1)
    if max_h is not None:
        y0 = max(0, y0)
        y1 = min(max_h, y1)
    return (x0, y0, x1, y1)


def rect_intersection_area(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def rect_iou_xy(a, b):
    inter = rect_intersection_area(a, b)
    if inter <= 0:
        return 0.0
    union = rect_area_xy(a) + rect_area_xy(b) - inter
    return inter / max(union, 1e-6)

def bbox_px_to_pts(bbox_px, img_w, img_h, page_w_pts, page_h_pts):
    x0, y0, x1, y1 = bbox_px
    return (
        x0 * page_w_pts / img_w,
        y0 * page_h_pts / img_h,
        x1 * page_w_pts / img_w,
        y1 * page_h_pts / img_h,
    )


def score_bbox_for_category(category, bbox_px, layout_regions, img_w, img_h, page_w_pts, page_h_pts):
    """
    Returns a soft score.
    Higher = better region fit.
    Negative = likely wrong region.
    """
    rect_pts = bbox_px_to_pts(bbox_px, img_w, img_h, page_w_pts, page_h_pts)

    title_rect = layout_regions.get("title_block")
    bom_rect = layout_regions.get("bom")
    notes_rect = layout_regions.get("notes")

    title_iou = rect_iou_xy(rect_pts, title_rect) if title_rect else 0.0
    bom_iou = rect_iou_xy(rect_pts, bom_rect) if bom_rect else 0.0
    notes_iou = rect_iou_xy(rect_pts, notes_rect) if notes_rect else 0.0

    score = 0.0

    if category == "title_block":
        score += 20.0 * title_iou
        score -= 8.0 * bom_iou
        score -= 6.0 * notes_iou

    elif category == "bom":
        score += 20.0 * bom_iou
        score -= 10.0 * title_iou
        score -= 8.0 * notes_iou

    elif category == "notes":
        score += 20.0 * notes_iou
        score -= 10.0 * bom_iou
        score -= 8.0 * title_iou

    elif category in {"dimensions", "gdt", "surface_finish", "weld_symbols"}:
        # prefer non-title/non-bom/non-notes regions
        score += 8.0 * (1.0 - max(title_iou, bom_iou, notes_iou))
        score -= 10.0 * title_iou
        score -= 10.0 * bom_iou
        score -= 6.0 * notes_iou

    return score


def normalize_text_basic(s: str) -> str:
    s = str(s or "").strip().lower()
    s = s.replace("_", " ")
    s = s.replace("–", "-").replace("—", "-")
    s = " ".join(s.split())
    return s


def block_to_rect_text(block):
    x0, y0, x1, y1, text = block[:5]
    return (x0, y0, x1, y1), normalize_text_basic(text)


def infer_layout_regions(page):
    """
    Dynamically infer title block, BOM, notes, and drawing-body priors
    from page text blocks. No fixed percentages.
    """
    page_rect = page.rect
    pw, ph = page_rect.width, page_rect.height

    raw_blocks = page.get_text("blocks")
    blocks = []
    for b in raw_blocks:
        rect, text = block_to_rect_text(b)
        if not text:
            continue
        x0, y0, x1, y1 = rect
        w = x1 - x0
        h = y1 - y0
        area = max(w * h, 1.0)
        cx = (x0 + x1) / 2
        cy = (y0 + y1) / 2
        density = len(text) / area

        blocks.append({
            "rect": rect,
            "text": text,
            "cx": cx,
            "cy": cy,
            "w": w,
            "h": h,
            "area": area,
            "density": density,
        })

    def score_title_block(b):
        txt = b["text"]
        score = 0.0
        keywords = ["drawn", "checked", "approved", "scale", "sheet", "rev", "material", "tolerance"]
        score += sum(8 for k in keywords if k in txt)
        score += 4.0 * (b["cx"] / max(pw, 1))
        score += 6.0 * (b["cy"] / max(ph, 1))   # lower is stronger
        score += 3.0 if b["w"] > pw * 0.12 else 0.0
        return score

    def score_bom(b):
        txt = b["text"]
        score = 0.0
        keywords = ["part", "description", "qty", "sl", "no"]
        score += sum(10 for k in keywords if k in txt)
        score += 5.0 * (b["cx"] / max(pw, 1))   # right side
        score -= 2.0 * (b["cy"] / max(ph, 1))   # prefer upper
        return score

    def score_notes(b):
        txt = b["text"]
        score = 0.0
        keywords = ["note", "notes", "burr", "rust", "free from"]
        score += sum(10 for k in keywords if k in txt)
        if txt.startswith("1.") or txt.startswith("note"):
            score += 8.0
        score += 5.0 * (b["cy"] / max(ph, 1))   # lower
        score -= 2.0 * (b["cx"] / max(pw, 1))   # left preferred
        score += 2.0 if len(txt) > 30 else 0.0
        return score

    title_candidates = sorted(blocks, key=score_title_block, reverse=True)
    bom_candidates = sorted(blocks, key=score_bom, reverse=True)
    note_candidates = sorted(blocks, key=score_notes, reverse=True)

    title_block = None
    bom_block = None
    notes_block = None

    for b in title_candidates[:5]:
        if score_title_block(b) > 10:
            title_block = expand_rect_xy(b["rect"], 8, pw, ph)
            break

    for b in bom_candidates[:8]:
        rect = expand_rect_xy(b["rect"], 8, pw, ph)
        if title_block and rect_iou_xy(rect, title_block) > 0.30:
            continue
        if score_bom(b) > 8:
            bom_block = rect
            break

    # notes often span multiple lines/blocks -> merge bottom-left note-like blocks
    note_like = []
    for b in note_candidates[:10]:
        if score_notes(b) > 8:
            note_like.append(b["rect"])
    if note_like:
        notes_block = expand_rect_xy(union_rects_xy(note_like), 10, pw, ph)

    regions = {
        "title_block": title_block,
        "bom": bom_block,
        "notes": notes_block,
        "page": (0, 0, pw, ph),
    }

    return regions



def normalize_text(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip()
    s = s.replace("_", " ")
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def _rect_area(rect) -> float:
    return max(0.0, (rect.x1 - rect.x0)) * max(0.0, (rect.y1 - rect.y0))


def _rect_iou_fitz(a, b) -> float:
    inter_x0 = max(a.x0, b.x0)
    inter_y0 = max(a.y0, b.y0)
    inter_x1 = min(a.x1, b.x1)
    inter_y1 = min(a.y1, b.y1)

    if inter_x1 <= inter_x0 or inter_y1 <= inter_y0:
        return 0.0

    inter = (inter_x1 - inter_x0) * (inter_y1 - inter_y0)
    area_a = _rect_area(a)
    area_b = _rect_area(b)
    union = max(area_a + area_b - inter, 1e-6)
    return inter / union


def _merge_rects(rects):
    if not rects:
        return None
    x0 = min(r.x0 for r in rects)
    y0 = min(r.y0 for r in rects)
    x1 = max(r.x1 for r in rects)
    y1 = max(r.y1 for r in rects)
    return fitz.Rect(x0, y0, x1, y1)


def _dedup_search_rects(rects, iou_thresh: float = 0.70, near_px: float = 3.0):
    kept = []
    for rect in sorted(rects, key=lambda r: (_rect_area(r), r.x0), reverse=True):
        duplicate = False
        for k in kept:
            same_close = (
                abs(rect.x0 - k.x0) <= near_px and
                abs(rect.y0 - k.y0) <= near_px and
                abs(rect.x1 - k.x1) <= near_px and
                abs(rect.y1 - k.y1) <= near_px
            )
            if same_close or _rect_iou_fitz(rect, k) >= iou_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(rect)
    return kept


def _merge_line_rects(rects, x_gap: float = 16.0, y_tol: float = 8.0):
    """
    Merge nearby rectangles that belong to the same line/phrase.
    Useful for BOM descriptions, notes, title block text.
    """
    if not rects:
        return []

    rects = sorted(rects, key=lambda r: (round(r.y0 / 4) * 4, r.x0))
    groups = []

    for rect in rects:
        placed = False
        for grp in groups:
            merged = _merge_rects(grp)
            same_line = abs(rect.y0 - merged.y0) <= y_tol or abs(rect.y1 - merged.y1) <= y_tol
            close_x = rect.x0 <= merged.x1 + x_gap
            overlap_x = not (rect.x1 < merged.x0 or rect.x0 > merged.x1)
            if same_line and (close_x or overlap_x):
                grp.append(rect)
                placed = True
                break

        if not placed:
            groups.append([rect])

    return [_merge_rects(g) for g in groups if g]


def _cluster_token_hits(token_hits, x_gap: float = 18.0, y_tol: float = 10.0):
    """
    token_hits: list of (rect, token)
    Returns grouped token clusters with merged boxes.
    """
    if not token_hits:
        return []

    token_hits = sorted(token_hits, key=lambda t: (round(t[0].y0 / 4) * 4, t[0].x0))
    groups = []

    for rect, token in token_hits:
        placed = False
        for grp in groups:
            grp_rect = _merge_rects([x[0] for x in grp])
            same_line = abs(rect.y0 - grp_rect.y0) <= y_tol or abs(rect.y1 - grp_rect.y1) <= y_tol
            close_x = rect.x0 <= grp_rect.x1 + x_gap
            overlap_x = not (rect.x1 < grp_rect.x0 or rect.x0 > grp_rect.x1)
            if same_line and (close_x or overlap_x):
                grp.append((rect, token))
                placed = True
                break

        if not placed:
            groups.append([(rect, token)])

    clustered = []
    for grp in groups:
        rects = [x[0] for x in grp]
        tokens = [x[1] for x in grp]
        clustered.append({
            "rect": _merge_rects(rects),
            "tokens": sorted(set(tokens)),
            "token_count": len(set(tokens)),
        })

    return clustered


def _field_detection_limit(category: str, field: str, value: str) -> int:
    """
    Keep output clean.
    One semantic field -> usually one box.
    """
    if category in {"notes", "gdt", "dimensions", "title_block"}:
        return 1

    if category == "bom":
        return 1

    return 1


def _prefer_token_fallback(category: str, value: str) -> bool:
    """
    Prevent noisy fallback for bare numeric values.
    """
    value_norm = normalize_text(str(value))

    # Do not token-fallback on bare numeric strings
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value_norm):
        return False

    # For short GD&T-ish values, token fallback is usually noisy
    if category in {"dimensions", "gdt"} and len(value_norm) <= 4:
        return False

    return True

def generate_search_candidates(value: str, category: str) -> list[str]:
    """
    Return multiple normalized search variants for a value.
    Ordered from strongest to weakest.
    """
    if not value:
        return []

    raw = str(value).strip()
    norm = normalize_text(raw)

    candidates = []
    def add(v):
        v = normalize_text(v)
        if v and v not in candidates:
            candidates.append(v)

    add(raw)
    add(norm)

    # underscore / spacing variants
    add(raw.replace("_", " "))
    add(raw.replace(" ", "_"))

    # dash variants
    add(raw.replace("-", " "))
    add(raw.replace("-", ""))

    # BOM / part-number variants
    if category == "bom":
        add(re.sub(r"[_\-\s]", "", raw))
        add(raw.replace("_", " "))
        add(raw.replace("_", ""))

    # GD&T / dimensions numeric equivalents
    numeric_like = re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", norm)
    if numeric_like:
        for v in NUMERIC_EQUIVALENT_MAP.get(norm, [norm]):
            add(v)

    # Thread / mixed engineering notation
    add(raw.replace("X", " x "))
    add(raw.replace("x", " X "))
    add(raw.replace("mm", " mm"))

    return candidates

def rect_iou(a: tuple, b: tuple) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b

    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)

    if inter_x1 <= inter_x0 or inter_y1 <= inter_y0:
        return 0.0

    inter = (inter_x1 - inter_x0) * (inter_y1 - inter_y0)
    area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1, (bx1 - bx0) * (by1 - by0))
    return inter / float(area_a + area_b - inter)







# ─────────────────────────────────────────────────────────────────────────────
# DETECTION DATA CLASS
# ─────────────────────────────────────────────────────────────────────────────

class Detection:
    """One detected/extracted value with its bounding box location."""

   
    def __init__(self, category: str, field: str, value: str,
                 bbox_px: tuple, page_w: int, page_h: int,
                 status: str = "clear", source: str = "controlled"):
        self.category = category
        self.field = field
        self.value = value
        self.bbox_px = bbox_px
        self.page_w = page_w
        self.page_h = page_h
        self.status = status
        self.source = source

    @property
    def bbox_normalized(self) -> dict:
        x0, y0, x1, y1 = self.bbox_px
        return {
            "x": round(x0 / self.page_w, 5),
            "y": round(y0 / self.page_h, 5),
            "w": round((x1 - x0) / self.page_w, 5),
            "h": round((y1 - y0) / self.page_h, 5),
        }

    @property
    def label(self) -> str:
        """Short label for the box overlay."""
        color_info = CATEGORY_COLORS.get(self.category, DEFAULT_COLOR)
        cat_name = color_info["display"]
        # Truncate value for label
        val = self.value[:30] + "..." if len(self.value) > 30 else self.value
        return f"{cat_name}: {val}"

    @property
    def short_label(self) -> str:
        """Very short label — just the value."""
        val = self.value[:25] + "..." if len(self.value) > 25 else self.value
        return val

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "field": self.field,
            "value": self.value,
            "bbox_px": list(self.bbox_px),
            "bbox_normalized": self.bbox_normalized,
            "status": self.status,
            "source": self.source,
            "label": self.label,
        }


# ─────────────────────────────────────────────────────────────────────────────
# TEXT SEARCH IN PDF
# ─────────────────────────────────────────────────────────────────────────────

def search_text_in_page(page, search_str: str, category: str = "", max_hits: int = 8) -> list[dict]:
    """
    Search page text and return ranked match objects:
    [
        {
            "rect": fitz.Rect(...),
            "score": 100.0,
            "match_type": "phrase" | "token",
            "matched_text": "..."
        }
    ]

    Improvements:
    - full phrase search first
    - merge nearby fragments into one phrase box
    - stop token fallback if phrase hit exists
    - token fallback only when needed
    - stricter handling for noisy numeric matches
    """
    if not search_str or not isinstance(search_str, str):
        return []

    candidates = generate_search_candidates(search_str, category)
    phrase_results = []

    def add_phrase_results(rects, matched_text, score_base=100):
        rects = _dedup_search_rects(rects)
        rects = _merge_line_rects(rects)

        for rect in rects:
            phrase_results.append({
                "rect": rect,
                "score": float(score_base + min(len(normalize_text(matched_text)) * 0.8, 25)),
                "match_type": "phrase",
                "matched_text": matched_text,
            })

    # 1) PHRASE SEARCH FIRST
    for cand in candidates:
        if not cand or len(cand) > 300:
            continue

        # exact / normalized full phrase
        hits = page.search_for(cand, quads=False)
        if hits:
            add_phrase_results(hits, cand, score_base=120)

        # simplified engineering variant
        simplified = re.sub(r"[±⊥∥○⊕↗⌒⌭⌀Ø°]", "", cand).strip()
        if simplified and simplified != cand:
            hits = page.search_for(simplified, quads=False)
            if hits:
                add_phrase_results(hits, simplified, score_base=110)

    if phrase_results:
        # dedup merged phrase results
        cleaned = []
        for item in sorted(phrase_results, key=lambda x: (x["score"], -_rect_area(x["rect"])), reverse=True):
            duplicate = False
            for kept in cleaned:
                if _rect_iou_fitz(item["rect"], kept["rect"]) > 0.50:
                    duplicate = True
                    break
            if not duplicate:
                cleaned.append(item)

        return cleaned[:max_hits]

    # 2) TOKEN FALLBACK ONLY IF NO PHRASE HIT
    if not _prefer_token_fallback(category, search_str):
        return []

    token_results = []
    seen_tokens = set()

    for cand in candidates:
        if not cand or len(cand) > 300:
            continue

        tokens = re.split(r"[\s,;|:/()±\[\]_\-]+", cand)
        significant_tokens = [
            t.strip()
            for t in tokens
            if len(t.strip()) >= 2 and re.search(r"[A-Za-z0-9]", t)
        ]

        # remove duplicates and too-generic single characters
        significant_tokens = [t for t in significant_tokens if t.lower() not in {"mm", "qty", "part", "no"}]

        if len(significant_tokens) < 2:
            continue

        token_hits = []
        for tok in significant_tokens:
            tok_norm = tok.lower()
            if tok_norm in seen_tokens:
                continue

            hits = page.search_for(tok, quads=False)
            if hits:
                for rect in hits:
                    token_hits.append((rect, tok))

            seen_tokens.add(tok_norm)

        if not token_hits:
            continue

        clusters = _cluster_token_hits(token_hits)

        # require cluster to match enough unique tokens
        min_tokens_needed = 2
        if category in {"notes", "bom", "title_block"} and len(significant_tokens) >= 4:
            min_tokens_needed = 3

        for cluster in clusters:
            if cluster["token_count"] < min_tokens_needed:
                continue

            rect = cluster["rect"]
            token_count = cluster["token_count"]

            token_results.append({
                "rect": rect,
                "score": float(35 + token_count * 12),
                "match_type": "token",
                "matched_text": " ".join(cluster["tokens"]),
            })

    cleaned = []
    for item in sorted(token_results, key=lambda x: (x["score"], -_rect_area(x["rect"])), reverse=True):
        duplicate = False
        for kept in cleaned:
            if _rect_iou_fitz(item["rect"], kept["rect"]) > 0.45:
                duplicate = True
                break
        if not duplicate:
            cleaned.append(item)

    return cleaned[:max_hits]


def pdf_rect_to_pixel(rect, page_w_pts: float, page_h_pts: float,
                      img_w: int, img_h: int) -> tuple:
    """
    Convert a fitz.Rect (in PDF points) to pixel coordinates
    on the rendered image.
    Returns (x0, y0, x1, y1) in pixels.
    """
    scale_x = img_w / page_w_pts
    scale_y = img_h / page_h_pts

    x0 = int(rect.x0 * scale_x)
    y0 = int(rect.y0 * scale_y)
    x1 = int(rect.x1 * scale_x)
    y1 = int(rect.y1 * scale_y)

    # Expand box for visibility
    x0 = max(0, x0 - EXPAND_PX)
    y0 = max(0, y0 - EXPAND_PX)
    x1 = min(img_w, x1 + EXPAND_PX)
    y1 = min(img_h, y1 + EXPAND_PX)

    return (x0, y0, x1, y1)


# ─────────────────────────────────────────────────────────────────────────────
# EXTRACTION RESULT PARSERS  — pull searchable values from each task
# ─────────────────────────────────────────────────────────────────────────────

def _get_parsed(task_data: dict,
                category: str | None = None,
                prefer_source: str = "auto") -> dict:
    """
    Extract the parsed JSON from a task result dict.

    Safe replacement:
    - keeps the same helper name
    - supports category-specific source priority
    - allows optional forced preference
    - falls back gracefully without breaking current callers
    """
    if not isinstance(task_data, dict):
        return {}

    # If task_data itself already looks like parsed output, return it
    if any(k in task_data for k in [
        "title_block", "dimensions", "gdt", "bom", "notes", "surface_finish", "weld_symbols"
    ]):
        return task_data

    source_orders = {
        "title_block": ["crop_result", "controlled_prompt", "basic_prompt", "full_page_result"],
        "dimensions":  ["controlled_prompt", "basic_prompt", "crop_result", "full_page_result"],
        "gdt":         ["controlled_prompt", "basic_prompt", "crop_result", "full_page_result"],
        "bom":         ["controlled_prompt", "basic_prompt", "crop_result", "full_page_result"],
        "notes":       ["controlled_prompt", "basic_prompt", "crop_result", "full_page_result"],
    }

    default_order = ["controlled_prompt", "basic_prompt", "crop_result", "full_page_result"]

    # If user explicitly wants one source first, try that first
    if prefer_source and prefer_source != "auto":
        forced_map = {
            "controlled": "controlled_prompt",
            "basic": "basic_prompt",
            "crop": "crop_result",
            "full": "full_page_result",
        }
        forced_key = forced_map.get(prefer_source, prefer_source)
        forced_src = task_data.get(forced_key, {})
        if isinstance(forced_src, dict):
            forced_parsed = forced_src.get("parsed", {})
            if isinstance(forced_parsed, dict) and forced_parsed and "error" not in forced_parsed:
                return forced_parsed

    order = source_orders.get(category, default_order)

    for key in order:
        src = task_data.get(key, {})
        if isinstance(src, dict):
            parsed = src.get("parsed", {})
            if isinstance(parsed, dict) and parsed and "error" not in parsed:
                return parsed

    return {}


def _candidate_parsed_sources(task_data: dict, category: str) -> list[tuple[str, dict]]:
    """
    Return parsed sources in priority order for a category.
    We will later choose the source that gives the best detections.
    """
    if not isinstance(task_data, dict):
        return []

    order = {
        "title_block": ["crop_result", "controlled_prompt", "basic_prompt", "full_page_result"],
        "dimensions":  ["controlled_prompt", "basic_prompt", "crop_result", "full_page_result"],
        "gdt":         ["controlled_prompt", "basic_prompt", "crop_result", "full_page_result"],
        "bom":         ["controlled_prompt", "basic_prompt", "crop_result", "full_page_result"],
        "notes":       ["controlled_prompt", "basic_prompt", "crop_result", "full_page_result"],
    }.get(category, ["controlled_prompt", "basic_prompt", "crop_result", "full_page_result"])

    results = []

    for key in order:
        src = task_data.get(key, {})
        if isinstance(src, dict):
            parsed = src.get("parsed", {})
            if isinstance(parsed, dict) and parsed and "error" not in parsed:
                results.append((key, parsed))

    # direct parsed fallback
    if any(k in task_data for k in [
        "title_block", "dimensions", "gdt", "bom", "notes", "surface_finish", "weld_symbols"
    ]):
        results.append(("direct", task_data))

    return results

def extract_searchable_values(category: str, parsed: dict) -> list[dict]:
    """
    Returns a richer structure instead of plain tuples.

    Each item:
    {
        "field": "...",
        "value": "...",
        "status": "...",
        "priority": 100,
        "kind": "raw|value|token"
    }
    """
    results = []

    def add(field, value, status="clear", priority=50, kind="raw"):
        if value is None:
            return
        value = str(value).strip()
        if not value:
            return
        results.append({
            "field": field,
            "value": value,
            "status": status,
            "priority": priority,
            "kind": kind,
        })

    if category == "title_block":
        tb = parsed.get("title_block", parsed)
        if isinstance(tb, dict):
            for key, val in tb.items():
                if key.endswith("_flagged") or key.endswith("_original"):
                    continue
                if val and isinstance(val, (str, int, float)) and not isinstance(val, bool):
                    status = "flagged" if tb.get(f"{key}_flagged") else "clear"
                    add(key, str(val), status=status, priority=100, kind="raw")

    elif category == "dimensions":
        for i, dim in enumerate(parsed.get("dimensions", [])):
            if not isinstance(dim, dict):
                continue

            raw = dim.get("raw_text")
            val = dim.get("value")
            typ = dim.get("type")
            status = dim.get("status", "clear")

            # Prefer richer engineering strings first
            if raw:
                add(f"dim[{i}].raw_text", raw, status=status, priority=100, kind="raw")

            # Search value only as fallback and at lower priority
            if val and str(val) != str(raw):
                add(f"dim[{i}].value", val, status=status, priority=40, kind="value")

            # For thread-like dimensions, richer tokens
            if raw and any(ch in str(raw) for ch in ["M", "X", "x", "Ø", "⌀", "R"]):
                add(f"dim[{i}].rich", raw, status=status, priority=110, kind="raw")

    elif category == "gdt":
        for i, entry in enumerate(parsed.get("gdt", [])):
            if not isinstance(entry, dict):
                continue

            raw = entry.get("raw_text")
            tol = entry.get("tolerance")
            datums = entry.get("datums", [])
            status = entry.get("status", "clear")

            if raw:
                add(f"gdt[{i}].raw_text", raw, status=status, priority=120, kind="raw")

            # Combine tolerance + datum for stronger search like "0.4 A"
            if tol and datums:
                joined = f"{tol} {' '.join(map(str, datums))}"
                add(f"gdt[{i}].tol_datums", joined, status=status, priority=100, kind="raw")

            if tol:
                add(f"gdt[{i}].tolerance", tol, status=status, priority=30, kind="value")

        for i, entry in enumerate(parsed.get("surface_finish", [])):
            if isinstance(entry, dict):
                raw = entry.get("raw_text") or entry.get("value")
                if raw:
                    add(f"surface[{i}]", raw, priority=110, kind="raw")
            elif isinstance(entry, str) and entry:
                add(f"surface[{i}]", entry, priority=110, kind="raw")

    elif category == "bom":
        for i, row in enumerate(parsed.get("bom", [])):
            if not isinstance(row, dict):
                continue
            for key in ["part_number", "description", "qty", "material"]:
                val = row.get(key)
                if val and isinstance(val, (str, int, float)):
                    pr = 110 if key in ("part_number", "description") else 60
                    add(f"bom[{i}].{key}", str(val), priority=pr, kind="raw")

    elif category == "notes":
        for i, note in enumerate(parsed.get("notes", [])):
            if isinstance(note, dict):
                text = note.get("text")
                num = note.get("number")
                if text:
                    # First use a short but still stable prefix
                    short = text[:80] if len(text) > 80 else text
                    add(f"note[{i}].text", short, priority=100, kind="raw")
                    if num is not None:
                        add(f"note[{i}].numbered", f"{num}. {short}", priority=120, kind="raw")
            elif isinstance(note, str) and note:
                short = note[:80] if len(note) > 80 else note
                add(f"note[{i}]", short, priority=100, kind="raw")

    results.sort(key=lambda x: x["priority"], reverse=True)
    return results

def _semantic_base_field(field: str) -> str:
    """
    Collapse variants of the same semantic item to one base key.
    """
    field = str(field)

    # notes
    field = re.sub(r"\.numbered$", "", field)
    field = re.sub(r"\.text$", "", field)

    # dimensions
    field = re.sub(r"\.raw_text$", "", field)
    field = re.sub(r"\.value$", "", field)
    field = re.sub(r"\.rich$", "", field)

    # gdt
    field = re.sub(r"\.raw_text$", "", field)
    field = re.sub(r"\.tol_datums$", "", field)
    field = re.sub(r"\.tolerance$", "", field)

    return field
# ─────────────────────────────────────────────────────────────────────────────
# ANNOTATION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class AnnotationEngine:
    """
    Annotates engineering drawing images with YOLO-style bounding boxes
    showing what the vision model extracted.

    Usage:
        engine = AnnotationEngine("drawing.pdf", page_index=0, dpi=300)
        images = engine.annotate_all(extraction_results, output_folder="./annot")
    """

    def __init__(self, pdf_path: str, page_index: int = 0, dpi: int = 300):
        self.pdf_path = pdf_path
        self.page_index = page_index
        self.dpi = dpi

        # Render the page image
        self.page_img = self._render_page()
        self.img_w, self.img_h = self.page_img.size

        # Open page for text search
        self.doc = fitz.open(pdf_path)
        self.page = self.doc[page_index]
        self.page_rect = self.page.rect
        self.page_w_pts = self.page_rect.width
        self.page_h_pts = self.page_rect.height

        # Font for labels
        self.font = self._load_font()

        # All detections across categories
        self.detections: list[Detection] = []
        self.layout_regions = infer_layout_regions(self.page)

    def _render_page(self) -> Image.Image:
        """Render PDF page to PIL Image at the specified DPI."""
        doc = fitz.open(self.pdf_path)
        page = doc[self.page_index]
        zoom = self.dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        doc.close()
        return img

    def _load_font(self) -> ImageFont.FreeTypeFont:
        """Load a font for labels. Falls back to default if not available."""
        font_paths = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        ]
        for fp in font_paths:
            if os.path.exists(fp):
                try:
                    return ImageFont.truetype(fp, LABEL_FONT_SIZE)
                except Exception:
                    continue
        return ImageFont.load_default()

    def close(self):
        """Close the PDF document."""
        if self.doc:
            self.doc.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # ── Core: find detections for a category ─────────────────────────────

    def find_detections(self, category: str, task_data: dict) -> list[Detection]:
        """
        Improved detection flow:
        - tries multiple parsed sources
        - uses stronger phrase-first search
        - keeps only best box per semantic field
        - uses score-based source selection, not just raw count
        - stronger final dedup
        """
        source_candidates = _candidate_parsed_sources(task_data, category)
        if not source_candidates:
            return []

        best_payload = []
        best_source = None
        best_score = -1.0

        for source_name, parsed in source_candidates:
            values = extract_searchable_values(category, parsed)
            source_payload = []
            matched_fields = set()
            source_score = 0.0

            for item in values:
                field = item["field"]
                value = item["value"]
                status = item["status"]

                keep_limit = _field_detection_limit(category, field, value)

                matches = search_text_in_page(
                    self.page,
                    value,
                    category=category,
                    max_hits=max(6, keep_limit * 4)
                )

                if not matches:
                    continue

                selected_for_item = []

                for match in sorted(matches, key=lambda m: (m["score"], -_rect_area(m["rect"])), reverse=True):
                    rect = match["rect"]

                    bbox_px = pdf_rect_to_pixel(
                        rect,
                        self.page_w_pts,
                        self.page_h_pts,
                        self.img_w,
                        self.img_h,
                    )

                    # region filter
                    layout_score = score_bbox_for_category(
                        category=category,
                        bbox_px=bbox_px,
                        layout_regions=self.layout_regions,
                        img_w=self.img_w,
                        img_h=self.img_h,
                        page_w_pts=self.page_w_pts,
                        page_h_pts=self.page_h_pts,
                    )

                    # Hard reject only clearly bad fits
                    if layout_score < -2.0:
                        continue

                    combined_score = match["score"] + layout_score

                    bw = bbox_px[2] - bbox_px[0]
                    bh = bbox_px[3] - bbox_px[1]

                    if bw < MIN_BOX_SIZE or bh < MIN_BOX_SIZE:
                        continue

                    # per-item dedup
                    duplicate = False
                    for kept in selected_for_item:
                        if rect_iou(bbox_px, kept["bbox_px"]) > 0.40:
                            duplicate = True
                            break

                    if duplicate:
                        continue

                    selected_for_item.append({
                        "bbox_px": bbox_px,
                        "score": combined_score,
                        "match_type": match["match_type"],
                        "matched_text": match["matched_text"],
                    })

                    if len(selected_for_item) >= keep_limit:
                        break

                for picked in selected_for_item:
                    det = Detection(
                        category=category,
                        field=field,
                        value=value,
                        bbox_px=picked["bbox_px"],
                        page_w=self.img_w,
                        page_h=self.img_h,
                        status=status,
                        source=source_name,
                    )

                    source_payload.append({
                        "det": det,
                        "score": picked["score"],
                        "field": field,
                        "value": value,
                    })

                    matched_fields.add(field)
                    source_score += picked["score"]

            # final dedup for this source
            deduped_payload = []
            for item in sorted(source_payload, key=lambda x: x["score"], reverse=True):
                det = item["det"]
                duplicate = False

                for kept in deduped_payload:
                    kdet = kept["det"]

                    same_field = det.field == kdet.field
                    same_value = normalize_text(str(det.value)) == normalize_text(str(kdet.value))

                    same_semantic_item = _semantic_base_field(det.field) == _semantic_base_field(kdet.field)
                    same_region = rect_iou(det.bbox_px, kdet.bbox_px) > 0.35

                    # Exact duplicate
                    if same_field and same_value and same_region:
                        duplicate = True
                        break

                    # Semantic duplicate: keep stronger representation, drop weaker one
                    if same_semantic_item and same_region:
                        duplicate = True
                        break

                if not duplicate:
                    deduped_payload.append(item)

            # source ranking: quality + coverage
            source_score += 25.0 * len({x["det"].field for x in deduped_payload})

            if source_score > best_score:
                best_score = source_score
                best_payload = deduped_payload
                best_source = source_name

        final_detections = [x["det"] for x in best_payload]

        print(f"    [annotate] {category}: using source={best_source} detections={len(final_detections)} score={best_score:.1f}")
        return final_detections

    # ── Drawing functions ─────────────────────────────────────────────────

    def _draw_boxes(self, img: Image.Image, detections: list[Detection],
                    show_labels: bool = True) -> Image.Image:
        """
        Draw YOLO-style bounding boxes on a copy of the image.
        Each box has a colored border, semi-transparent fill, and a label tag.
        """
        overlay = img.copy().convert("RGBA")
        draw = ImageDraw.Draw(overlay, "RGBA")

        for det in detections:
            colors = CATEGORY_COLORS.get(det.category, DEFAULT_COLOR)
            x0, y0, x1, y1 = det.bbox_px

            # Semi-transparent fill
            if colors.get("fill"):
                draw.rectangle([x0, y0, x1, y1], fill=colors["fill"])

            draw.rectangle([x0, y0, x1, y1], outline=colors["box"], width=BOX_THICKNESS)

            # Corner accents (YOLO-style corner marks)
            corner_len = min(12, (x1 - x0) // 3, (y1 - y0) // 3)
            c = colors["box"]
            lw = BOX_THICKNESS + 1
            # Top-left
            draw.line([(x0, y0), (x0 + corner_len, y0)], fill=c, width=lw)
            draw.line([(x0, y0), (x0, y0 + corner_len)], fill=c, width=lw)
            # Top-right
            draw.line([(x1, y0), (x1 - corner_len, y0)], fill=c, width=lw)
            draw.line([(x1, y0), (x1, y0 + corner_len)], fill=c, width=lw)
            # Bottom-left
            draw.line([(x0, y1), (x0 + corner_len, y1)], fill=c, width=lw)
            draw.line([(x0, y1), (x0, y1 - corner_len)], fill=c, width=lw)
            # Bottom-right
            draw.line([(x1, y1), (x1 - corner_len, y1)], fill=c, width=lw)
            draw.line([(x1, y1), (x1, y1 - corner_len)], fill=c, width=lw)

            # Label tag above the box
            if show_labels:
                label_text = det.short_label
                try:
                    bbox = self.font.getbbox(label_text)
                    tw = bbox[2] - bbox[0]
                    th = bbox[3] - bbox[1]
                except AttributeError:
                    tw, th = draw.textsize(label_text, font=self.font)

                lx = x0
                ly = y0 - th - LABEL_PADDING * 2 - 2
                if ly < 0:
                    ly = y1 + 2  # Put below if no room above

                # Label background
                draw.rectangle(
                    [lx, ly, lx + tw + LABEL_PADDING * 2, ly + th + LABEL_PADDING * 2],
                    fill=colors["label_bg"]
                )
                # Label text
                draw.text(
                    (lx + LABEL_PADDING, ly + LABEL_PADDING),
                    label_text,
                    fill=colors["label_text"],
                    font=self.font
                )

        # Convert back to RGB
        return overlay.convert("RGB")

    def _draw_legend(self, img: Image.Image,
                     categories: list[str]) -> Image.Image:
        """
        Add a color legend bar at the bottom of the image.
        """
        legend_h = 40
        new_img = Image.new("RGB",
                            (img.width, img.height + legend_h),
                            (255, 255, 255))
        new_img.paste(img, (0, 0))

        draw = ImageDraw.Draw(new_img)
        x_offset = 20
        y_center = img.height + legend_h // 2

        for cat in categories:
            colors = CATEGORY_COLORS.get(cat, DEFAULT_COLOR)
            # Color swatch
            sw = 16
            draw.rectangle(
                [x_offset, y_center - sw // 2, x_offset + sw, y_center + sw // 2],
                fill=colors["box"], outline=colors["box"]
            )
            # Label
            label = colors["display"]
            try:
                bbox = self.font.getbbox(label)
                tw = bbox[2] - bbox[0]
            except AttributeError:
                tw = len(label) * 8
            draw.text(
                (x_offset + sw + 6, y_center - 8),
                label, fill=(60, 60, 60), font=self.font
            )
            x_offset += sw + tw + 30

        return new_img

    # ── Public API ────────────────────────────────────────────────────────

    def annotate_category(self, category: str, task_data: dict,
                          output_folder: str,
                          show_labels: bool = True) -> dict:
        """
        Annotate a single extraction category.

        Args:
            category:      "title_block", "dimensions", "gdt", "bom", "notes"
            task_data:     The task result dict from the extractor
            output_folder: Where to save the annotated image
            show_labels:   Whether to show text labels on boxes

        Returns:
            {
                "category": "dimensions",
                "detection_count": 12,
                "image_path": "/path/to/annotated_dimensions.png",
                "detections": [...]
            }
        """
        out_dir = Path(output_folder)
        out_dir.mkdir(parents=True, exist_ok=True)

        detections = self.find_detections(category, task_data)
        self.detections.extend(detections)

        # Draw
        annotated = self._draw_boxes(self.page_img, detections,
                                     show_labels=show_labels)
        annotated = self._draw_legend(annotated, [category])

        # Save
        filename = f"annotated_{category}.png"
        filepath = out_dir / filename
        annotated.save(filepath, format="PNG")

        print(f"    [annotate] {category}: {len(detections)} detections → {filepath}")

        return {
        "category": category,
        "detection_count": len(detections),
        "image_path": str(filepath),
        "image_filename": filename,
        "detections": [d.to_dict() for d in detections],
        "sources_used": sorted(list({d.source for d in detections})) if detections else [],
    }

    def annotate_all(self, extraction_results: dict,
                     output_folder: str,
                     show_labels: bool = True) -> dict:
        """
        Annotate all extraction categories at once.

        Args:
            extraction_results: dict mapping task keys to their results, e.g.:
                {
                    "task1_title_block": {...},
                    "task2_dimensions": {...},
                    "task3_gdt": {...},
                    "task6_bom": {...},
                    "task7_notes": {...},
                }
            output_folder: Where to save all annotated images
            show_labels:   Show text labels on boxes

        Returns:
            {
                "total_detections": 42,
                "combined_image": "/path/to/annotated_all.png",
                "per_category": {...},
                "manifest_path": "/path/to/detection_manifest.json",
            }
        """
        out_dir = Path(output_folder)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Map task keys to categories
        TASK_CATEGORY_MAP = {
            "task1_title_block": "title_block",
            "task2_dimensions":  "dimensions",
            "task3_gdt":         "gdt",
            "task6_bom":         "bom",
            "task7_notes":       "notes",
        }

        self.detections = []  # reset
        per_category = {}
        active_categories = []

        for task_key, category in TASK_CATEGORY_MAP.items():
            task_data = extraction_results.get(task_key)
            if not task_data:
                continue

            result = self.annotate_category(
                category, task_data, output_folder,
                show_labels=show_labels
            )
            per_category[category] = result
            if result["detection_count"] > 0:
                active_categories.append(category)

        # ── Combined image: all detections on one image ──────────────────
        if self.detections:
            combined = self._draw_boxes(self.page_img, self.detections,
                                        show_labels=show_labels)
            combined = self._draw_legend(combined, active_categories)
            combined_path = out_dir / "annotated_all.png"
            combined.save(combined_path, format="PNG")
            print(f"    [annotate] COMBINED: {len(self.detections)} total → {combined_path}")
        else:
            combined_path = None
            print(f"    [annotate] No detections found across any category.")

        # ── Also save a clean (no-label) version ─────────────────────────
        if self.detections:
            clean = self._draw_boxes(self.page_img, self.detections,
                                     show_labels=False)
            clean = self._draw_legend(clean, active_categories)
            clean_path = out_dir / "annotated_all_clean.png"
            clean.save(clean_path, format="PNG")

        # ── Save the base page image too ─────────────────────────────────
        base_path = out_dir / "base_page.png"
        self.page_img.save(base_path, format="PNG")

        # ── Build manifest ───────────────────────────────────────────────
        manifest = {
            "pdf_path": self.pdf_path,
            "page_index": self.page_index,
            "dpi": self.dpi,
            "image_size": [self.img_w, self.img_h],
            "total_detections": len(self.detections),
            "categories": {
                cat: {
                    "count": info["detection_count"],
                    "image": info["image_filename"],
                    "color": CATEGORY_COLORS.get(cat, DEFAULT_COLOR)["box"],
                }
                for cat, info in per_category.items()
            },
            "combined_image": "annotated_all.png" if combined_path else None,
            "clean_image": "annotated_all_clean.png" if self.detections else None,
            "base_image": "base_page.png",
            "all_detections": [d.to_dict() for d in self.detections],
        }

        manifest_path = out_dir / "detection_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        return {
            "total_detections": len(self.detections),
            "combined_image": str(combined_path) if combined_path else None,
            "base_image": str(base_path),
            "per_category": per_category,
            "manifest_path": str(manifest_path),
            "manifest": manifest,
        }


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE FUNCTION  — call from the main extractor pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_annotation_pipeline(pdf_path: str, page_index: int, dpi: int,
                            extraction_results: dict,
                            output_folder: str,
                            show_labels: bool = True) -> dict:
    """
    Convenience wrapper: create engine, annotate all, close, return results.

    Call this from your main extractor code after all tasks complete:

        from annotation_engine import run_annotation_pipeline

        annot_results = run_annotation_pipeline(
            pdf_path=pdf_path,
            page_index=0,
            dpi=300,
            extraction_results=all_task_results,
            output_folder="./session_123/annotations",
        )
    """
    print(f"\n  ── Annotation Pipeline ──")
    print(f"    PDF: {pdf_path}  |  Page: {page_index}  |  DPI: {dpi}")

    with AnnotationEngine(pdf_path, page_index, dpi) as engine:
        results = engine.annotate_all(
            extraction_results, output_folder,
            show_labels=show_labels
        )

    print(f"    Total detections: {results['total_detections']}")
    print(f"    Output: {output_folder}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# STANDALONE CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """
    Standalone mode: annotate from existing task JSON files.

    Usage:
        python annotation_engine.py --pdf drawing.pdf --results-dir ./results/dpi_300
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Annotation Engine — YOLO-style bounding box overlay"
    )
    parser.add_argument("--pdf", required=True, help="Path to engineering drawing PDF")
    parser.add_argument("--results-dir", required=True,
                        help="Folder containing task1_*.json .. task7_*.json")
    parser.add_argument("--page", type=int, default=0, help="Page index (default: 0)")
    parser.add_argument("--dpi", type=int, default=300, help="DPI (default: 300)")
    parser.add_argument("--output", default=None,
                        help="Output folder (default: <results-dir>/annotations)")
    parser.add_argument("--no-labels", action="store_true",
                        help="Disable text labels on boxes")

    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = args.output or str(results_dir / "annotations")

    # Load task JSONs
    task_files = {
        "task1_title_block": "task1_title_block.json",
        "task2_dimensions":  "task2_dimensions.json",
        "task3_gdt":         "task3_gdt.json",
        "task6_bom":         "task6_bom.json",
        "task7_notes":       "task7_notes.json",
    }

    extraction_results = {}
    for task_key, filename in task_files.items():
        fp = results_dir / filename
        if fp.exists():
            with open(fp, "r", encoding="utf-8") as f:
                extraction_results[task_key] = json.load(f)
            print(f"  Loaded {filename}")
        else:
            print(f"  Skipped {filename} (not found)")

    if not extraction_results:
        print("ERROR: No task result files found.")
        return

    results = run_annotation_pipeline(
        pdf_path=args.pdf,
        page_index=args.page,
        dpi=args.dpi,
        extraction_results=extraction_results,
        output_folder=output_dir,
        show_labels=not args.no_labels,
    )

    print(f"\n  Done! {results['total_detections']} detections annotated.")
    print(f"  Combined image: {results['combined_image']}")
    print(f"  Manifest: {results['manifest_path']}")


if __name__ == "__main__":
    main()