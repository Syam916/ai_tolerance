"""
coordinate_evidence.py  v3
==========================
CHANGE vs v2: region_filter now uses CENTER-based containment instead of
              overlap-based containment.  The overlap approach caused a 3-pixel
              sliver match that made approved_date ground to the wrong row.
"""

from __future__ import annotations
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import fitz


# ─────────────────────────────────────────────────────────────────────────────
# NORMALISATION
# ─────────────────────────────────────────────────────────────────────────────

def _norm(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().upper()
    s = re.sub(r"\s+", " ", s)
    return s


def _tokenize(s: str) -> set[str]:
    tokens = re.split(r"[\s_\-./,;:()]+", _norm(s))
    return {t for t in tokens if len(t) >= 1}


def token_overlap_score(a: str, b: str) -> float:
    ta = _tokenize(a);  tb = _tokenize(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# ─────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvidenceItem:
    text:       str
    bbox_pts:   tuple
    bbox_px:    tuple
    kind:       str        # "word" | "line" | "block" | "merged"
    block_no:   int   = 0
    line_no:    int   = 0
    word_no:    int   = 0
    confidence: float = 1.0

    @property
    def text_norm(self) -> str:
        return _norm(self.text)

    @property
    def centre(self) -> tuple[float, float]:
        x0,y0,x1,y1 = self.bbox_px
        return (x0+x1)/2, (y0+y1)/2


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _pts_to_px(bbox_pts, pw, ph, img_w, img_h, expand=4):
    x0,y0,x1,y1 = bbox_pts
    sx = img_w/pw;  sy = img_h/ph
    return (
        max(0,      int(x0*sx) - expand),
        max(0,      int(y0*sy) - expand),
        min(img_w,  int(x1*sx) + expand),
        min(img_h,  int(y1*sy) + expand),
    )


def _rect_overlap(a, b) -> bool:
    ax0,ay0,ax1,ay1 = a;  bx0,by0,bx1,by1 = b
    return ax1 >= bx0 and ax0 <= bx1 and ay1 >= by0 and ay0 <= by1


def _centre_in_region(bbox: tuple, region: tuple) -> bool:
    """True if the bbox CENTRE is inside region."""
    x0,y0,x1,y1 = bbox
    rx0,ry0,rx1,ry1 = region
    cx = (x0+x1)/2;  cy = (y0+y1)/2
    return rx0 <= cx <= rx1 and ry0 <= cy <= ry1


def _merge_pts_rects(rects):
    if not rects:
        return None
    return (
        min(r[0] for r in rects), min(r[1] for r in rects),
        max(r[2] for r in rects), max(r[3] for r in rects),
    )


# ─────────────────────────────────────────────────────────────────────────────
# EVIDENCE STORE
# ─────────────────────────────────────────────────────────────────────────────

class EvidenceStore:

    def __init__(self, items, img_w, img_h, page_w_pts, page_h_pts, dpi):
        self.items       = items
        self.img_w       = img_w
        self.img_h       = img_h
        self.page_w_pts  = page_w_pts
        self.page_h_pts  = page_h_pts
        self.dpi         = dpi
        # Exact-match index
        self._exact: dict[str, list[EvidenceItem]] = defaultdict(list)
        for item in items:
            self._exact[item.text_norm].append(item)

    # ── Exact ─────────────────────────────────────────────────────────────────
    def search_exact(self, query: str) -> list[EvidenceItem]:
        return list(self._exact.get(_norm(query), []))

    # ── Phrase / substring ────────────────────────────────────────────────────
    def search_phrase(self, query: str,
                      kind_filter: Optional[str] = None) -> list[EvidenceItem]:
        hits = self.search_exact(query)
        if hits:
            return [h for h in hits if not kind_filter or h.kind == kind_filter]
        q = _norm(query)
        return [
            item for item in self.items
            if (not kind_filter or item.kind == kind_filter) and q in item.text_norm
        ]

    # ── Fuzzy token-overlap ───────────────────────────────────────────────────
    def search_fuzzy(self, query: str, min_score: float = 0.5,
                     kind_filter: Optional[str] = None,
                     max_results: int = 10) -> list[tuple[EvidenceItem, float]]:
        q = _norm(query)
        if not q:
            return []
        scored = []
        for item in self.items:
            if kind_filter and item.kind != kind_filter:
                continue
            s = token_overlap_score(q, item.text_norm)
            if s >= min_score:
                scored.append((item, s))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:max_results]

    # ── Merged-word phrase ────────────────────────────────────────────────────
    def search_phrase_merged(self, query: str,
                             max_merge_span_px: int = 400) -> list[EvidenceItem]:
        """
        Multi-token search merging adjacent word hits.
        max_merge_span_px: reject merged bbox if it spans more than this many px
        in either dimension (prevents giant nonsense boxes from 'R3 TYP' etc.)
        """
        tokens = [t for t in re.split(r"[\s_\-./]+", _norm(query)) if len(t) >= 2]
        if not tokens:
            return []

        # Full phrase first
        full = _norm(query)
        for item in self.items:
            if item.kind in ("line", "block") and full in item.text_norm:
                return [item]

        found_tokens = {}
        for tok in tokens:
            hits = self.search_exact(tok)
            if not hits:
                hits = [i for i in self.items if i.kind == "word" and tok in i.text_norm]
            if hits:
                found_tokens[tok] = hits

        if len(found_tokens) < max(2, len(tokens) // 2):
            return []

        candidate_rects = [found_tokens[tok][0].bbox_pts for tok in found_tokens]
        if not candidate_rects:
            return []

        merged_pts = _merge_pts_rects(candidate_rects)
        x0,y0,x1,y1 = merged_pts

        # FIX: reject merged box that is unreasonably large
        span_x = x1 - x0
        span_y = y1 - y0
        # Convert max_merge_span_px to pts (approx)
        pts_limit = max_merge_span_px * 72.0 / self.dpi
        if span_x > pts_limit or span_y > pts_limit:
            return []

        merged_px = _pts_to_px(merged_pts, self.page_w_pts, self.page_h_pts,
                                self.img_w, self.img_h)
        return [EvidenceItem(
            text=query, bbox_pts=merged_pts, bbox_px=merged_px,
            kind="merged", confidence=0.80,
        )]

    # ── Region filter — CENTER-BASED (FIX: was overlap-based) ─────────────────
    def region_filter(self, items: list[EvidenceItem],
                      region_bbox_px: tuple) -> list[EvidenceItem]:
        """
        Return only items whose CENTRE is inside region_bbox_px.

        Changed from overlap-based to centre-based so that a 3-px sliver
        overlap no longer incorrectly places a date in the wrong row.
        """
        if not region_bbox_px:
            return items
        return [item for item in items
                if _centre_in_region(item.bbox_px, region_bbox_px)]

    # ── Best match ────────────────────────────────────────────────────────────
    def best_match(self, query: str,
                   region_bbox_px: Optional[tuple] = None,
                   kind_priority: str = "line") -> Optional[EvidenceItem]:
        """
        Return the single best EvidenceItem for a query.
        Priority: exact → phrase → merged → fuzzy.
        Region filter uses centre-based containment.
        """
        def prefer(hits):
            if region_bbox_px:
                filtered = self.region_filter(hits, region_bbox_px)
                hits = filtered if filtered else hits
            priority = [h for h in hits if h.kind == kind_priority] or hits
            return priority[0] if priority else None

        # 1) Exact
        hits = self.search_exact(query)
        if hits:
            r = prefer(hits)
            if r:
                return r

        # 2) Phrase / substring
        hits = self.search_phrase(query)
        if hits:
            lhits = [h for h in hits if h.kind in ("line", "block")] or hits
            r = prefer(lhits)
            if r:
                return r

        # 3) Merged words
        hits = self.search_phrase_merged(query)
        if hits:
            r = prefer(hits)
            if r:
                return r

        # 4) Fuzzy
        scored = self.search_fuzzy(query, min_score=0.55)
        if scored:
            r = prefer([s[0] for s in scored])
            if r:
                return r

        return None

    def __len__(self):
        return len(self.items)


# ─────────────────────────────────────────────────────────────────────────────
# BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_evidence_store(pdf_path: str, page_index: int, dpi: int) -> EvidenceStore:
    doc  = fitz.open(pdf_path)
    page = doc[page_index]
    pr   = page.rect
    pw, ph = pr.width, pr.height
    zoom = dpi / 72.0
    mat  = fitz.Matrix(zoom, zoom)
    pix  = page.get_pixmap(matrix=mat, alpha=False)
    img_w, img_h = pix.width, pix.height

    items: list[EvidenceItem] = []

    def add(text, bbox_pts, kind, bn=0, ln=0, wn=0, conf=1.0):
        text = text.strip()
        if not text:
            return
        bpx = _pts_to_px(bbox_pts, pw, ph, img_w, img_h)
        items.append(EvidenceItem(
            text=text, bbox_pts=bbox_pts, bbox_px=bpx,
            kind=kind, block_no=bn, line_no=ln, word_no=wn,
            confidence=conf,
        ))

    # Word-level
    raw_words = page.get_text("words")
    for w in raw_words:
        x0,y0,x1,y1,text,bn,ln,wn = w
        add(text, (x0,y0,x1,y1), "word", bn, ln, wn)

    # Line-level (merge words on same block+line)
    line_groups = defaultdict(list)
    for w in raw_words:
        x0,y0,x1,y1,text,bn,ln,wn = w
        text = text.strip()
        if text:
            line_groups[(int(bn),int(ln))].append((x0,y0,x1,y1,text))

    for (bn,ln), wl in sorted(line_groups.items()):
        wl.sort(key=lambda w: w[0])
        merged_text = " ".join(w[4] for w in wl)
        bpts = (min(w[0] for w in wl), min(w[1] for w in wl),
                max(w[2] for w in wl), max(w[3] for w in wl))
        add(merged_text, bpts, "line", bn, ln)

    # Block-level
    raw_blocks = page.get_text("blocks")
    for b in raw_blocks:
        x0,y0,x1,y1 = b[0],b[1],b[2],b[3]
        text = b[4]; bn = b[5] if len(b)>5 else 0
        add(text.strip(), (x0,y0,x1,y1), "block", bn)

    doc.close()
    print(f"    [evidence] Page {page_index} @{dpi}dpi: "
          f"{len(raw_words)} words, {len(line_groups)} lines, "
          f"{len(raw_blocks)} blocks → {len(items)} items")
    return EvidenceStore(items, img_w, img_h, pw, ph, dpi)


def filter_evidence_store_to_regions(
    store: EvidenceStore,
    regions_px: list[tuple],
) -> EvidenceStore:
    """
    Keep evidence items whose bbox centre lies inside at least one pixel region.
    Used in YOLO flow so grounding searches only inside detected drawing views.
    """
    if not regions_px:
        return store
    kept: list[EvidenceItem] = []
    for it in store.items:
        if any(_centre_in_region(it.bbox_px, r) for r in regions_px):
            kept.append(it)
    print(f"    [evidence] YOLO view filter: {len(store.items)} → {len(kept)} items "
          f"({len(regions_px)} region(s))")
    return EvidenceStore(
        kept, store.img_w, store.img_h, store.page_w_pts, store.page_h_pts, store.dpi
    )