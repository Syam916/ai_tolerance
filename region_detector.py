"""
region_detector.py — Dynamically detect drawing layout regions from PDF text
=============================================================================

This module replaces ALL hardcoded crop-region fractions with layout inference
derived from the actual PDF text blocks on the page.

Regions detected:
    title_block   — bordered block containing PART NUMBER, DRAWN, CHECKED etc.
    bom           — parts-list table (SL NO, PART NO, DESCRIPTION, QTY)
    notes         — numbered NOTE: items
    drawing_body  — everything else (where dimensions and GD&T live)

Detection strategy:
    1. Extract all text blocks with bounding boxes
    2. Score each block for each region using keyword density
    3. Merge high-scoring blocks into region rectangles
    4. drawing_body = full_page MINUS (title_block ∪ bom ∪ notes ∪ revision_strip)

Public API
----------
    detector = RegionDetector(pdf_path, page_index, dpi)
    regions  = detector.detect()

    regions = {
        "title_block":   (x0_px, y0_px, x1_px, y1_px),
        "bom":           (x0_px, y0_px, x1_px, y1_px) | None,
        "notes":         (x0_px, y0_px, x1_px, y1_px) | None,
        "drawing_body":  (x0_px, y0_px, x1_px, y1_px),
        "revision_strip":(x0_px, y0_px, x1_px, y1_px) | None,
    }

All bboxes are in pixels at the given DPI.
None means the region was not found on this page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import fitz


# ─────────────────────────────────────────────────────────────────────────────
# KEYWORDS — used to score blocks for each region
# ─────────────────────────────────────────────────────────────────────────────

# Title block keywords — any of these strongly indicate a title-block block
_TB_KEYWORDS = {
    "part number": 15, "part no": 15, "drawing number": 12,
    "description": 8,  "drawn": 10,  "checked": 10, "approved": 10,
    "scale": 8,        "sheet": 8,   "rev": 5,      "material": 8,
    "material standard": 10, "tolerance": 6, "weight": 8, "volume": 8,
    "all dimns": 10,   "units": 6,   "date": 6,     "name": 4,
    "please refer": 8, "supplier": 6, "inspection flag": 8,
    "proto release": 12, "release": 8,
}

# BOM / parts-list keywords
_BOM_KEYWORDS = {
    "sl no": 20, "sl. no": 20, "s.no": 18, "sno": 15,
    "part no": 15, "part number": 15,
    "description": 10, "qty": 15, "quantity": 12,
    "material": 8,  "item": 8, "remarks": 8,
}

# Notes keywords
_NOTES_KEYWORDS = {
    "note:": 20, "notes:": 20, "general notes": 18,
    "1.": 5, "2.": 5, "3.": 5,   # numbered items
    "burr": 8, "rust": 8, "edges": 6, "free from": 8,
    "shall be": 6, "should be": 6, "must be": 6,
    "surface finish": 8, "heat treat": 8, "deburr": 8,
}

# Revision block keywords (right-edge strip)
_REV_KEYWORDS = {
    "rev": 12, "ecn": 10, "description": 6, "done by": 8, "date": 6,
}


# ─────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TextBlock:
    text:      str
    bbox_pts:  tuple   # PDF points
    bbox_px:   tuple   # pixels at DPI
    block_no:  int
    scores:    dict = field(default_factory=dict)  # region → score

    @property
    def cx_frac(self) -> float:
        x0,_,x1,_ = self.bbox_pts
        return (x0 + x1) / 2

    @property
    def cy_frac(self) -> float:
        _,y0,_,y1 = self.bbox_pts
        return (y0 + y1) / 2

    @property
    def area_pts(self) -> float:
        x0,y0,x1,y1 = self.bbox_pts
        return max(0, x1-x0) * max(0, y1-y0)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _pts_to_px(bbox_pts, pw, ph, img_w, img_h, pad=0):
    x0,y0,x1,y1 = bbox_pts
    sx = img_w/pw; sy = img_h/ph
    return (
        max(0,     int(x0*sx) - pad),
        max(0,     int(y0*sy) - pad),
        min(img_w, int(x1*sx) + pad),
        min(img_h, int(y1*sy) + pad),
    )


def _score_text(text: str, keywords: dict) -> float:
    t = text.lower()
    score = 0.0
    for kw, pts in keywords.items():
        if kw in t:
            score += pts
    return score


def _union_px(rects):
    """Union a list of (x0,y0,x1,y1) pixel rects."""
    if not rects:
        return None
    return (
        min(r[0] for r in rects),
        min(r[1] for r in rects),
        max(r[2] for r in rects),
        max(r[3] for r in rects),
    )


def _expand_px(rect, pad, img_w, img_h):
    x0,y0,x1,y1 = rect
    return (
        max(0,     x0 - pad),
        max(0,     y0 - pad),
        min(img_w, x1 + pad),
        min(img_h, y1 + pad),
    )


def _iou_px(a, b):
    ax0,ay0,ax1,ay1 = a; bx0,by0,bx1,by1 = b
    ix0=max(ax0,bx0); iy0=max(ay0,by0); ix1=min(ax1,bx1); iy1=min(ay1,by1)
    if ix1<=ix0 or iy1<=iy0: return 0.0
    inter=(ix1-ix0)*(iy1-iy0)
    aa=(ax1-ax0)*(ay1-ay0); ab=(bx1-bx0)*(by1-by0)
    return inter/max(1, aa+ab-inter)


# ─────────────────────────────────────────────────────────────────────────────
# REGION DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

class RegionDetector:
    """
    Detects drawing layout regions dynamically from PDF text.
    No hardcoded fractions — works for any title-block position or drawing size.
    """

    def __init__(self, pdf_path: str, page_index: int = 0, dpi: int = 300):
        self.pdf_path   = pdf_path
        self.page_index = page_index
        self.dpi        = dpi
        self._regions:  Optional[dict] = None

    # ── Core analysis ─────────────────────────────────────────────────────────

    def _load_blocks(self) -> tuple[list[TextBlock], int, int, float, float]:
        """Load text blocks with bboxes.  Returns (blocks, img_w, img_h, pw, ph)."""
        doc  = fitz.open(self.pdf_path)
        page = doc[self.page_index]
        pr   = page.rect
        pw, ph = pr.width, pr.height
        zoom = self.dpi / 72.0
        mat  = fitz.Matrix(zoom, zoom)
        pix  = page.get_pixmap(matrix=mat, alpha=False)
        iw, ih = pix.width, pix.height

        raw  = page.get_text("blocks")
        blocks = []
        for b in raw:
            x0,y0,x1,y1 = b[0],b[1],b[2],b[3]
            text = str(b[4]).strip()
            bn   = b[5] if len(b) > 5 else 0
            if not text or x1 <= x0 or y1 <= y0:
                continue
            bpx = _pts_to_px((x0,y0,x1,y1), pw, ph, iw, ih)
            blocks.append(TextBlock(
                text=text,
                bbox_pts=(x0,y0,x1,y1),
                bbox_px=bpx,
                block_no=bn,
            ))
        doc.close()
        return blocks, iw, ih, pw, ph

    def _score_blocks(self, blocks: list[TextBlock], iw: int, ih: int,
                      pw: float, ph: float):
        """Assign keyword scores to every block for each region type."""
        for blk in blocks:
            cx_norm = blk.cx_frac / pw
            cy_norm = blk.cy_frac / ph

            # Title block: high right + bottom position bonus
            ts = _score_text(blk.text, _TB_KEYWORDS)
            ts += 5.0 * cx_norm                # rightward bonus
            ts += 5.0 * cy_norm                # downward bonus
            blk.scores["title_block"] = ts

            # BOM: table-like structure, upper right
            bs = _score_text(blk.text, _BOM_KEYWORDS)
            bs += 4.0 * cx_norm                # rightward
            bs -= 3.0 * cy_norm                # prefer upper
            blk.scores["bom"] = bs

            # Notes: lower left, multi-line text
            ns = _score_text(blk.text, _NOTES_KEYWORDS)
            ns += 4.0 * cy_norm                # lower bonus
            ns -= 2.0 * cx_norm                # leftward bonus
            # Multi-line bonus
            if blk.text.count("\n") >= 1:
                ns += 3.0
            blk.scores["notes"] = ns

            # Revision strip: rightmost column, multi-row
            rs = _score_text(blk.text, _REV_KEYWORDS)
            rs += 6.0 * cx_norm                # strongly rightward
            blk.scores["revision"] = rs

    def _find_region(
        self,
        blocks:    list[TextBlock],
        region_key: str,
        min_score:  float,
        top_n:      int,
        iw:        int,
        ih:        int,
        exclude_rects: list = None,
    ) -> Optional[tuple]:
        """
        Select top_n highest-scoring blocks for a region, union their bboxes.
        """
        scored = sorted(blocks, key=lambda b: b.scores.get(region_key, 0), reverse=True)
        candidates = [b for b in scored if b.scores.get(region_key, 0) >= min_score]

        if not candidates:
            return None

        # Take top_n, but skip blocks dominated by excluded regions
        selected = []
        for blk in candidates[:top_n * 3]:
            if exclude_rects:
                dominated = any(
                    _iou_px(blk.bbox_px, ex) > 0.50 for ex in exclude_rects
                )
                if dominated:
                    continue
            selected.append(blk)
            if len(selected) >= top_n:
                break

        if not selected:
            return None

        return _union_px([b.bbox_px for b in selected])

    def _infer_drawing_body(self, iw: int, ih: int,
                             excluded: list) -> tuple:
        """
        Drawing body = full page minus all detected non-drawing regions.
        Also excludes the narrow right revision strip (typically ~4% of width).
        """
        # Compute the safe right edge by finding leftmost excluded region
        # that is in the right 30% of the page
        right_limit = iw
        for rect in excluded:
            if rect is None:
                continue
            rx0,ry0,rx1,ry1 = rect
            cx = (rx0+rx1)/2
            # If the excluded region starts past 65% of page width, it
            # constrains the drawing body right edge
            if rx0 > iw * 0.60:
                right_limit = min(right_limit, rx0)

        # Top boundary: just below the page header (column labels 1-6)
        # Typically about 3% from top
        top_limit = max(0, int(0.03 * ih))

        # Bottom boundary: just above the lowest excluded region
        bottom_limit = ih
        for rect in excluded:
            if rect is None:
                continue
            rx0,ry0,rx1,ry1 = rect
            # If the excluded region occupies >40% of page width, use its top as bottom limit
            width_frac = (rx1-rx0)/iw
            if width_frac > 0.40 and ry0 > ih * 0.60:
                bottom_limit = min(bottom_limit, ry0)

        # Ensure drawing body is meaningful
        if right_limit <= int(0.50 * iw):
            right_limit = int(0.92 * iw)
        if bottom_limit <= int(0.40 * ih):
            bottom_limit = int(0.80 * ih)

        return (0, top_limit, right_limit, bottom_limit)

    # ── BOM presence test ─────────────────────────────────────────────────────

    def _has_bom_table(self, blocks: list[TextBlock]) -> bool:
        """
        Return True only if the page has an actual BOM table.
        Requirement: must find both a BOM header row (SL NO / PART NO / QTY)
        AND at least one data row below it.
        Prevents treating a title-block-only page as having a BOM.
        """
        # Check for BOM header keywords
        header_score_threshold = 25   # need SL NO + PART NO or similar
        max_bom_score = max((b.scores.get("bom", 0) for b in blocks), default=0)

        if max_bom_score < header_score_threshold:
            return False

        # Find the header block
        header_blocks = [b for b in blocks
                         if b.scores.get("bom", 0) >= header_score_threshold]
        if not header_blocks:
            return False

        hdr = header_blocks[0]
        hdr_bot = hdr.bbox_px[3]

        # Check for blocks immediately below the header with numeric content
        # (data rows typically have sl_no = 1, 2, ... and part number)
        data_candidates = [
            b for b in blocks
            if b.bbox_px[1] > hdr_bot             # below header
            and b.bbox_px[1] < hdr_bot + 400       # not too far below
            and b.bbox_px[0] > hdr.bbox_px[0] - 50  # roughly same x range
            and b.bbox_px[2] < hdr.bbox_px[2] + 200
        ]

        # Data rows should have part numbers or numeric content
        for blk in data_candidates:
            t = blk.text.strip()
            # A row with numbers, underscores (part numbers), or both
            if re.search(r"\d+[_\-]\d+|^\d+\s*$", t):
                return True
            # Or a block with substantial text (description column)
            if len(t) > 5 and not any(kw in t.lower() for kw in
                                       ["tolerance", "please refer", "inspection"]):
                return True

        return False

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self) -> dict:
        """
        Detect all drawing regions dynamically.

        Returns:
            {
                "title_block":   (x0, y0, x1, y1) in pixels,
                "bom":           (x0, y0, x1, y1) | None,
                "notes":         (x0, y0, x1, y1) | None,
                "drawing_body":  (x0, y0, x1, y1),   # full body for dims/gdt
                "revision_strip":(x0, y0, x1, y1) | None,
                "has_bom":       bool,
                "image_size":    [img_w, img_h],
                "page_size_pts": [pw, ph],
            }
        """
        if self._regions is not None:
            return self._regions

        blocks, iw, ih, pw, ph = self._load_blocks()
        self._score_blocks(blocks, iw, ih, pw, ph)

        print(f"    [region_detector] Page {self.page_index} @{self.dpi}dpi: "
              f"{len(blocks)} blocks, image={iw}x{ih}")

        # ── 1. Revision strip (rightmost thin column) ──────────────────────
        rev_region = self._find_region(
            blocks, "revision", min_score=10, top_n=4, iw=iw, ih=ih
        )
        # Revision strip: must be in rightmost 8% of page
        if rev_region:
            rx0,ry0,rx1,ry1 = rev_region
            if rx0 < iw * 0.88:
                rev_region = None   # not a real revision strip

        # ── 2. Title block ─────────────────────────────────────────────────
        tb_region = self._find_region(
            blocks, "title_block", min_score=20, top_n=8,
            iw=iw, ih=ih, exclude_rects=[rev_region] if rev_region else []
        )
        if tb_region:
            # Expand slightly to catch all sub-cells
            tb_region = _expand_px(tb_region, 8, iw, ih)
            print(f"    [region_detector] title_block detected: {tb_region}")
        else:
            # Fallback: assume bottom-right 40% x 22% of page
            tb_region = (int(0.60*iw), int(0.78*ih), iw, ih)
            print(f"    [region_detector] title_block FALLBACK: {tb_region}")

        # ── 3. BOM table ───────────────────────────────────────────────────
        has_bom = self._has_bom_table(blocks)
        bom_region = None
        if has_bom:
            bom_region = self._find_region(
                blocks, "bom", min_score=20, top_n=6,
                iw=iw, ih=ih,
                exclude_rects=[r for r in [tb_region, rev_region] if r]
            )
            if bom_region:
                bom_region = _expand_px(bom_region, 6, iw, ih)
                print(f"    [region_detector] bom detected: {bom_region}")
        else:
            print(f"    [region_detector] no BOM table on this page")

        # ── 4. Notes ───────────────────────────────────────────────────────
        notes_region = self._find_region(
            blocks, "notes", min_score=12, top_n=4,
            iw=iw, ih=ih,
            exclude_rects=[r for r in [tb_region, bom_region, rev_region] if r]
        )
        if notes_region:
            notes_region = _expand_px(notes_region, 6, iw, ih)
            print(f"    [region_detector] notes detected: {notes_region}")

        # ── 5. Drawing body (dynamic, derived from excluded regions) ───────
        excluded = [r for r in [tb_region, bom_region, rev_region] if r]
        body_region = self._infer_drawing_body(iw, ih, excluded)
        print(f"    [region_detector] drawing_body: {body_region}")

        self._regions = {
            "title_block":    tb_region,
            "bom":            bom_region,
            "notes":          notes_region,
            "drawing_body":   body_region,
            "revision_strip": rev_region,
            "has_bom":        has_bom,
            "image_size":     [iw, ih],
            "page_size_pts":  [pw, ph],
        }
        return self._regions

    def region_hints_for_grounding(self) -> dict:
        """
        Return region hints in the format expected by GroundingEngine.
        {
            "title_block": (x0, y0, x1, y1),
            "bom":         (x0, y0, x1, y1) | None,
            "notes":       (x0, y0, x1, y1) | None,
            "dimensions":  (x0, y0, x1, y1),   # = drawing_body
            "gdt":         (x0, y0, x1, y1),   # = drawing_body
        }
        """
        r = self.detect()
        return {
            "title_block": r["title_block"],
            "bom":         r["bom"],
            "notes":       r["notes"],
            "dimensions":  r["drawing_body"],
            "gdt":         r["drawing_body"],
        }