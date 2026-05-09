"""
grounding_engine.py  v4
=======================
FIXES vs v3
-----------
FIX 1  drawn_date / checked_date share same bbox
       Old approach: fixed expand=45 — still overlapping when rows are 30px apart.
       New approach: MIDPOINT BISECTION — each date's row-band is bounded by the
       midpoint between adjacent initials rows. Guarantees zero overlap.

FIX 2  Repeated dim collisions (75, 23, 26, 10.1 → same bbox for 2 entries)
       dedup_grounded_by_bbox now FULLY suppresses duplicate — the second
       GroundedField gets bbox_px=None AND collision=True so the annotator
       skips it entirely instead of drawing it twice.

FIX 3  GD&T '0.2' grounded to dimension area instead of GD&T frame
       For GD&T tolerances that are short numbers (e.g. '0.2', '0.4'),
       search using the full frame context string when available
       (e.g. '0.2 A B C' or '0.4 A') rather than bare '0.2'.
       Falls back to bare value only if context search fails.

FIX 4  company_name = None — source scorer penalises null critical fields
       Moved to extraction_selector.py (see that file for scoring fix).
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field as dc_field
from typing import Any, Optional

from coordinate_evidence import EvidenceStore, EvidenceItem, _norm, token_overlap_score


# ─────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GroundedField:
    category:    str
    field:       str
    value:       str
    bbox_px:     Optional[tuple]
    bbox_source: str   = "none"
    confidence:  float = 0.0
    match_text:  str   = ""
    collision:   bool  = False
    raw_text:    Optional[str] = None   # original text from drawing (e.g. "R3 TYP", "Ø6.2")

    @property
    def grounded(self) -> bool:
        return self.bbox_px is not None

    def to_dict(self) -> dict:
        d = {
            "category":    self.category,
            "field":       self.field,
            "value":       self.value,
            "bbox_px":     list(self.bbox_px) if self.bbox_px else None,
            "bbox_source": self.bbox_source,
            "confidence":  round(self.confidence, 4),
            "match_text":  self.match_text,
            "grounded":    self.grounded,
            "collision":   self.collision,
        }
        if self.raw_text and self.raw_text != self.value:
            d["raw_text"] = self.raw_text
        return d


@dataclass
class GroundedTask:
    category:        str
    fields:          list[GroundedField] = dc_field(default_factory=list)
    grounded_count:  int = 0
    total_count:     int = 0
    collision_count: int = 0

    def to_dict(self) -> dict:
        return {
            "category":        self.category,
            "grounded_count":  self.grounded_count,
            "total_count":     self.total_count,
            "collision_count": self.collision_count,
            "grounded_rate":   (
                f"{self.grounded_count}/{self.total_count}"
                if self.total_count else "0/0"
            ),
            "fields": [f.to_dict() for f in self.fields],
        }


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

_SKIP_KEYS = frozenset({
    "meta", "raw_response", "error", "unit_source",
    "json_valid", "status", "type", "modifier", "kind",
})
_SKIP_VALUES = frozenset({
    "null", "none", "clear", "uncertain", "partial",
    "linear", "diameter", "radius", "angle", "thread",
    "general", "inspection", "process", "tolerance", "other",
})

_TB_DATE_FIELDS   = {"drawn_date", "checked_date", "approved_date"}
_TB_INIT_FIELDS   = {"drawn_by",   "checked_by",   "approved_by"}
_TB_INIT_TO_DATE  = {
    "drawn_by":    "drawn_date",
    "checked_by":  "checked_date",
    "approved_by": "approved_date",
}

_BOM_ANCHOR_FIELDS    = {"part_number", "description"}
_BOM_DEPENDENT_FIELDS = {"qty", "sl_no", "material", "remarks"}


def _is_skip_key(k: str) -> bool:
    return k.endswith("_flagged") or k.endswith("_original") or k in _SKIP_KEYS

def _is_skip_value(v: str) -> bool:
    return _norm(v) in {_norm(s) for s in _SKIP_VALUES}


# ─────────────────────────────────────────────────────────────────────────────
# GEOMETRY
# ─────────────────────────────────────────────────────────────────────────────

def _bbox_iou(a: tuple, b: tuple) -> float:
    ax0,ay0,ax1,ay1 = a;  bx0,by0,bx1,by1 = b
    ix0=max(ax0,bx0); iy0=max(ay0,by0)
    ix1=min(ax1,bx1); iy1=min(ay1,by1)
    if ix1<=ix0 or iy1<=iy0: return 0.0
    inter=(ix1-ix0)*(iy1-iy0)
    aa=max(1,(ax1-ax0)*(ay1-ay0)); ab=max(1,(bx1-bx0)*(by1-by0))
    return inter/float(aa+ab-inter)


def _centre_in_region(bbox: tuple, region: tuple) -> bool:
    x0,y0,x1,y1 = bbox
    rx0,ry0,rx1,ry1 = region
    cx=(x0+x1)/2; cy=(y0+y1)/2
    return rx0<=cx<=rx1 and ry0<=cy<=ry1


def _row_band_midpoint(
    anchor_bbox_px: tuple,
    prev_anchor_px: Optional[tuple] = None,
    next_anchor_px: Optional[tuple] = None,
) -> tuple:
    """
    FIX 1: Compute a row band using midpoint bisection.
    Each band edge is the midpoint between adjacent row centres,
    guaranteeing non-overlapping bands even for closely-spaced rows.
    """
    ay0, ay1 = anchor_bbox_px[1], anchor_bbox_px[3]
    anchor_mid = (ay0 + ay1) / 2.0

    if prev_anchor_px is not None:
        py0, py1 = prev_anchor_px[1], prev_anchor_px[3]
        prev_mid  = (py0 + py1) / 2.0
        band_top  = (prev_mid + anchor_mid) / 2.0
    else:
        band_top = 0.0

    if next_anchor_px is not None:
        ny0, ny1 = next_anchor_px[1], next_anchor_px[3]
        next_mid  = (ny0 + ny1) / 2.0
        band_bot  = (anchor_mid + next_mid) / 2.0
    else:
        band_bot = 999999.0

    return (0, int(band_top), 999999, int(band_bot))


# ─────────────────────────────────────────────────────────────────────────────
# FIELD EXTRACTORS
# ─────────────────────────────────────────────────────────────────────────────

def _extract_fields(category: str, parsed: dict) -> list[tuple[int, str, str]]:
    triples: list[tuple[int, str, str]] = []

    def add(path, value, priority=50):
        if value is None: return
        s = str(value).strip()
        if not s or len(s) > 300 or _is_skip_value(s): return
        triples.append((priority, path, s))

    if category == "title_block":
        tb = parsed.get("title_block", parsed)
        if isinstance(tb, dict):
            high = {"part_number", "drawing_number", "revision", "description"}
            for key, val in tb.items():
                if _is_skip_key(key): continue
                add(f"title_block.{key}", val, 100 if key in high else 70)

    elif category == "dimensions":
        for i, dim in enumerate(parsed.get("dimensions", [])):
            if not isinstance(dim, dict): continue
            raw  = dim.get("raw_text")
            val  = dim.get("value")
            stat = dim.get("status", "clear")
            bp   = 90 if stat == "clear" else 55
            if raw:
                raw_stripped = re.sub(r"\s+TYP$", "", raw.strip(), flags=re.IGNORECASE)
                if raw_stripped != raw.strip():
                    # Has TYP suffix — try full text first (highest priority),
                    # then stripped as fallback (lower priority)
                    add(f"dim[{i}].raw_text_typ", raw.strip(), bp + 15)   # e.g. "R1.6 TYP"
                    add(f"dim[{i}].raw_text",    raw_stripped, bp + 10)   # fallback "R1.6"
                else:
                    add(f"dim[{i}].raw_text", raw.strip(), bp + 10)
            if val and str(val) != str(raw):
                add(f"dim[{i}].value", val, bp - 15)

    elif category == "gdt":
        for i, entry in enumerate(parsed.get("gdt", [])):
            if not isinstance(entry, dict): continue
            raw    = entry.get("raw_text")
            tol    = entry.get("tolerance")
            datums = entry.get("datums") or []
            stat   = entry.get("status", "clear")
            bp     = 90 if stat == "clear" else 55

            if raw:
                add(f"gdt[{i}].raw_text", raw, bp + 10)

            # FIX 3: context search (tol + datums) is most unique
            if tol and datums:
                add(f"gdt[{i}].tol_datums",
                    f"{tol} {' '.join(str(d) for d in datums)}", bp + 5)
            elif tol:
                # No datums — try with diameter prefix ("Ø0.2") first
                # to avoid bare "0.2" being claimed by a dimension entry
                tol_str = str(tol)
                tol_clean = tol_str.lstrip("Øø⌀")
                if tol_str != tol_clean:
                    # Has prefix — search "Ø0.2" and "⌀0.2"
                    add(f"gdt[{i}].tol_diameter",  f"Ø{tol_clean}", bp)
                    add(f"gdt[{i}].tol_diameter2", f"⌀{tol_clean}", bp - 3)
                # Always add bare number as last-resort fallback (lowest priority)
                add(f"gdt[{i}].tolerance", tol_clean, bp - 25)

        for i, sf in enumerate(parsed.get("surface_finish", [])):
            v = sf.get("raw_text") or sf.get("value") if isinstance(sf, dict) else str(sf)
            if v: add(f"surface[{i}]", v, 80)
        for i, ws in enumerate(parsed.get("weld_symbols", [])):
            v = ws.get("raw_text") or ws.get("value") if isinstance(ws, dict) else str(ws)
            if v: add(f"weld[{i}]", v, 80)

    elif category == "bom":
        for i, row in enumerate(parsed.get("bom", [])):
            if not isinstance(row, dict): continue
            for key, p in [("part_number", 110), ("description", 100),
                           ("qty", 70), ("material", 70),
                           ("sl_no", 60), ("remarks", 50)]:
                val = row.get(key)
                if val is not None: add(f"bom[{i}].{key}", val, p)

    elif category == "notes":
        for i, note in enumerate(parsed.get("notes", [])):
            if isinstance(note, dict):
                text = note.get("text"); num = note.get("number")
                if text:
                    short = text[:80] if len(text) > 80 else text
                    add(f"note[{i}].text", short, 100)
                    if num is not None:
                        add(f"note[{i}].numbered", f"{num}. {short[:60]}", 110)
            elif isinstance(note, str) and note:
                add(f"note[{i}]", note[:80], 100)

    triples.sort(key=lambda x: x[0], reverse=True)
    return triples


def _semantic_key(fp: str) -> str:
    return re.sub(
        r"\.(raw_text_typ|raw_text|value|rich|tol_datums|tol_diameter2|tol_diameter|tolerance|text|numbered)$",
        "", fp,
    )


# ─────────────────────────────────────────────────────────────────────────────
# FIX 2: Collision suppression — second duplicate gets bbox_px = None
# ─────────────────────────────────────────────────────────────────────────────

def _suppress_duplicate_bboxes(
    fields: list[GroundedField],
    iou_thresh: float = 0.80,
) -> int:
    """
    For fields with the same value AND same bbox:
    keep the first (highest priority), NULL the second.

    This is stricter than just marking collision=True — the annotator
    will see grounded=False and skip it entirely.
    """
    seen: list[GroundedField] = []
    n = 0
    for gf in fields:
        if not gf.grounded:
            seen.append(gf)
            continue
        duplicate = False
        for kept in seen:
            if not kept.grounded: continue
            same_val = _norm(gf.value) == _norm(kept.value)
            same_box = _bbox_iou(gf.bbox_px, kept.bbox_px) >= iou_thresh
            if same_val and same_box:
                # Null the bbox so annotator skips it
                gf.bbox_px     = None
                gf.bbox_source = "suppressed_duplicate"
                gf.collision   = True
                duplicate = True
                n += 1
                break
        seen.append(gf)
    return n


def _mark_collisions(fields: list[GroundedField], iou_thresh: float = 0.80) -> int:
    """Mark lower-priority fields sharing a bbox (different values)."""
    grounded = [f for f in fields if f.grounded]
    n = 0
    for i, fa in enumerate(grounded):
        for fb in grounded[i+1:]:
            if not fb.collision and fa.bbox_px and fb.bbox_px:
                if _bbox_iou(fa.bbox_px, fb.bbox_px) >= iou_thresh:
                    fb.collision = True
                    n += 1
    return n


def cross_task_collision_check(all_tasks, iou_thresh=0.90):
    records = []
    all_fields = []
    for gt in all_tasks.values():
        all_fields.extend(f for f in gt.fields if f.grounded)
    for i, fa in enumerate(all_fields):
        for fb in all_fields[i+1:]:
            if fa.category == fb.category: continue
            if fa.bbox_px and fb.bbox_px:
                iou = _bbox_iou(fa.bbox_px, fb.bbox_px)
                if iou >= iou_thresh:
                    records.append({
                        "type": "cross_category_collision", "iou": round(iou,3),
                        "a": {"cat":fa.category,"field":fa.field,"value":fa.value},
                        "b": {"cat":fb.category,"field":fb.field,"value":fb.value},
                    })
    return records


def resolve_cross_task_collisions(all_tasks: dict[str, GroundedTask], iou_thresh=0.85) -> int:
    """
    Find fields from different categories that grounded to the same box.
    Suppress the less appropriate one by setting bbox_px = None.
    Priority:
    - GD&T with proper symbols (⊕, ⊥, etc) > Dimension
    - Dimension > GD&T with only a plain number (likely a hallucination)
    - Non-notes > Notes
    Returns the number of cross-task suppressions made.
    """
    import re
    all_fields = []
    # Collect all grounded fields
    for gt in all_tasks.values():
        all_fields.extend(f for f in gt.fields if f.grounded)

    suppressed_count = 0
    # Sort fields so we process them deterministically based on confidence
    all_fields.sort(key=lambda f: f.confidence, reverse=True)

    for i, fa in enumerate(all_fields):
        if not fa.grounded:
            continue
        for fb in all_fields[i+1:]:
            if not fb.grounded or fa.category == fb.category:
                continue
            if not fa.bbox_px or not fb.bbox_px:
                continue
            
            iou = _bbox_iou(fa.bbox_px, fb.bbox_px)
            if iou >= iou_thresh:
                # Collision detected! Decide who wins.
                winner = fa
                loser = fb
                
                # Rule 1: GD&T vs Dimension
                cats = {fa.category, fb.category}
                if cats == {"gdt", "dimensions"}:
                    gdt_f = fa if fa.category == "gdt" else fb
                    dim_f = fb if fa.category == "gdt" else fa
                    rt = str(gdt_f.raw_text or gdt_f.value)
                    
                    # If GD&T label has structural symbols, it's a real GD&T box
                    if bool(re.search(r"[⊥∥—○⊕↗⌒⌭⌀⏥⌖⌗◎]", rt)):
                        winner, loser = gdt_f, dim_f
                    else:
                        # Otherwise it's probably just a number "0.2" that Dimension should own
                        winner, loser = dim_f, gdt_f
                
                # Rule 2: Note vs Anything else (Note loses, it's a fallback bucket)
                elif "notes" in cats:
                    note_f = fa if fa.category == "notes" else fb
                    other_f = fb if fa.category == "notes" else fa
                    winner, loser = other_f, note_f

                # In other cases, fa stays winner (higher confidence since we sorted)
                
                loser.bbox_px = None
                loser.bbox_source = "suppressed_cross_task"
                loser.collision = True
                suppressed_count += 1
                
    # Update category valid counts
    for gt in all_tasks.values():
        gt.grounded_count = sum(1 for f in gt.fields if f.grounded)
        
    return suppressed_count


# ─────────────────────────────────────────────────────────────────────────────
# GROUNDING ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class GroundingEngine:

    def __init__(self, evidence_store: EvidenceStore):
        self.store = evidence_store

    def _source_conf(self, item: EvidenceItem) -> tuple[str, float]:
        return {
            "word":   ("pdf_word",  0.88),
            "line":   ("pdf_line",  0.94),
            "block":  ("pdf_block", 0.80),
            "merged": ("merged",    0.75),
        }.get(item.kind, ("pdf_unknown", 0.70))

    def ground_value(
        self, field_path, value, category,
        region_hint_px=None, strict_region=False,
        raw_text=None,
    ) -> GroundedField:
        item = self.store.best_match(value, region_hint_px, "line")
        if item is None:
            return GroundedField(
                category=category, field=field_path, value=value,
                bbox_px=None, bbox_source="none", confidence=0.0,
                raw_text=raw_text,
            )
        if strict_region and region_hint_px:
            if not _centre_in_region(item.bbox_px, region_hint_px):
                return GroundedField(
                    category=category, field=field_path, value=value,
                    bbox_px=None, bbox_source="rejected_region", confidence=0.0,
                    match_text=f"outside region: {item.text!r}",
                    raw_text=raw_text,
                )
        src, conf = self._source_conf(item)
        return GroundedField(
            category=category, field=field_path, value=value,
            bbox_px=item.bbox_px, bbox_source=src,
            confidence=conf * item.confidence,
            match_text=item.text,
            raw_text=raw_text,
        )

    def ground_value_in_band(
        self, field_path, value, category, band: tuple,
    ) -> GroundedField:
        """Ground value constrained to a (x0,y0,x1,y1) band."""
        item = self.store.best_match(value, band, "line")
        if item is None:
            return GroundedField(
                category=category, field=field_path, value=value,
                bbox_px=None, bbox_source="none", confidence=0.0,
            )
        if not _centre_in_region(item.bbox_px, band):
            return GroundedField(
                category=category, field=field_path, value=value,
                bbox_px=None, bbox_source="rejected_band", confidence=0.0,
                match_text=f"not in band: {item.text!r}",
            )
        src, conf = self._source_conf(item)
        return GroundedField(
            category=category, field=field_path, value=value,
            bbox_px=item.bbox_px, bbox_source=src,
            confidence=conf * item.confidence,
            match_text=item.text,
        )

    # ── FIX 1: Two-pass title block with midpoint bisection ───────────────────

    def ground_title_block(self, parsed, region_hint_px=None):
        triples = _extract_fields("title_block", parsed)
        seen: dict[str, GroundedField] = {}

        pass1 = [(p,fp,v) for p,fp,v in triples
                 if not any(fp.endswith(f".{d}") for d in _TB_DATE_FIELDS)]
        pass2 = [(p,fp,v) for p,fp,v in triples
                 if any(fp.endswith(f".{d}") for d in _TB_DATE_FIELDS)]

        # Pass 1: ground all non-date fields
        for _,fp,v in pass1:
            sem = _semantic_key(fp)
            if sem in seen and seen[sem].grounded: continue
            gf = self.ground_value(fp, v, "title_block", region_hint_px, False)
            if sem not in seen or (gf.grounded and not seen[sem].grounded):
                seen[sem] = gf

        # Collect initials bboxes
        init_bboxes: dict[str, Optional[tuple]] = {}
        for ik in _TB_INIT_FIELDS:
            sem = _semantic_key(f"title_block.{ik}")
            gf  = seen.get(sem)
            init_bboxes[ik] = gf.bbox_px if (gf and gf.grounded) else None

        # Build ordered list for midpoint bisection
        init_order = ["drawn_by", "checked_by", "approved_by"]
        init_bboxes_ordered = [init_bboxes.get(k) for k in init_order]

        # FIX 1: midpoint bisection bands
        date_bands: dict[str, tuple] = {}
        for i, ik in enumerate(init_order):
            dk = _TB_INIT_TO_DATE[ik]
            anchor = init_bboxes.get(ik)
            if anchor is None:
                date_bands[dk] = (0, 0, 999999, 999999)  # no anchor → full page
                continue
            prev_anchor = init_bboxes_ordered[i-1] if i > 0 else None
            next_anchor = init_bboxes_ordered[i+1] if i < len(init_bboxes_ordered)-1 else None
            date_bands[dk] = _row_band_midpoint(anchor, prev_anchor, next_anchor)

        # Pass 2: date fields with midpoint bands
        for _,fp,v in pass2:
            sem = _semantic_key(fp)
            if sem in seen and seen[sem].grounded: continue
            date_key = next(
                (dk for dk in _TB_DATE_FIELDS if fp.endswith(f".{dk}")),
                None
            )
            if date_key and date_key in date_bands:
                gf = self.ground_value_in_band(fp, v, "title_block",
                                                date_bands[date_key])
            else:
                gf = self.ground_value(fp, v, "title_block", region_hint_px)
            if sem not in seen or (gf.grounded and not seen[sem].grounded):
                seen[sem] = gf

        task = GroundedTask(category="title_block")
        task.fields          = list(seen.values())
        task.grounded_count  = sum(1 for f in task.fields if f.grounded)
        task.total_count     = len(task.fields)
        task.collision_count = _mark_collisions(task.fields)
        print(f"    [grounding] title_block: "
              f"{task.grounded_count}/{task.total_count} grounded, "
              f"{task.collision_count} collisions")
        return task

    # ── BOM row-relative ──────────────────────────────────────────────────────

    def ground_bom(self, parsed, region_hint_px=None):
        triples = _extract_fields("bom", parsed)
        seen: dict[str, GroundedField] = {}
        row_anchors: dict[int, dict[str, GroundedField]] = {}

        def _row(fp):
            mo = re.search(r"bom\[(\d+)\]", fp)
            return int(mo.group(1)) if mo else None
        def _leaf(fp): return fp.rsplit(".", 1)[-1]

        for _,fp,v in triples:
            if _leaf(fp) not in _BOM_ANCHOR_FIELDS: continue
            sem = _semantic_key(fp)
            if sem in seen and seen[sem].grounded: continue
            gf = self.ground_value(fp, v, "bom", region_hint_px, False)
            if sem not in seen or (gf.grounded and not seen[sem].grounded):
                seen[sem] = gf
            if gf.grounded:
                ri = _row(fp)
                if ri is not None:
                    row_anchors.setdefault(ri, {})[_leaf(fp)] = gf

        for _,fp,v in triples:
            if _leaf(fp) not in _BOM_DEPENDENT_FIELDS: continue
            sem = _semantic_key(fp)
            if sem in seen and seen[sem].grounded: continue
            ri = _row(fp)
            anchor_bbox = None
            if ri is not None:
                anchors = row_anchors.get(ri, {})
                for ak in ("part_number", "description"):
                    if ak in anchors and anchors[ak].grounded:
                        anchor_bbox = anchors[ak].bbox_px; break
            if anchor_bbox:
                prev_row_anchor = row_anchors.get(ri-1, {}).get("part_number") or row_anchors.get(ri-1, {}).get("description")
                next_row_anchor = row_anchors.get(ri+1, {}).get("part_number") or row_anchors.get(ri+1, {}).get("description")
                band = _row_band_midpoint(
                    anchor_bbox,
                    prev_row_anchor.bbox_px if prev_row_anchor else None,
                    next_row_anchor.bbox_px if next_row_anchor else None,
                )
                gf = self.ground_value_in_band(fp, v, "bom", band)
            else:
                gf = self.ground_value(fp, v, "bom", region_hint_px)
            if sem not in seen or (gf.grounded and not seen[sem].grounded):
                seen[sem] = gf

        task = GroundedTask(category="bom")
        task.fields          = list(seen.values())
        task.grounded_count  = sum(1 for f in task.fields if f.grounded)
        task.total_count     = len(task.fields)
        task.collision_count = _mark_collisions(task.fields)
        print(f"    [grounding] bom: {task.grounded_count}/{task.total_count} grounded")
        return task

    # ── Generic task ──────────────────────────────────────────────────────────

    def ground_task(self, category, parsed, region_hint_px=None):
        if category == "title_block":
            return self.ground_title_block(parsed, region_hint_px)
        if category == "bom":
            return self.ground_bom(parsed, region_hint_px)

        # Build raw_text lookup so annotator can display original text
        list_key = "dimensions" if category == "dimensions" else category
        items_list = parsed.get(list_key, parsed.get("gdt", []))
        raw_text_map: dict[int, str] = {}
        for idx, item in enumerate(items_list if isinstance(items_list, list) else []):
            if isinstance(item, dict):
                rt = item.get("raw_text") or item.get("raw_text_original")
                if rt:
                    raw_text_map[idx] = str(rt)

        triples = _extract_fields(category, parsed)
        task    = GroundedTask(category=category)
        seen: dict[str, GroundedField] = {}
        strict = (category == "dimensions")

        for _,fp,v in triples:
            sem = _semantic_key(fp)
            if sem in seen and seen[sem].grounded: continue
            mo = re.search(r"\[(\d+)\]", fp)
            item_idx = int(mo.group(1)) if mo else -1
            rt = raw_text_map.get(item_idx)
            gf = self.ground_value(fp, v, category, region_hint_px,
                                   strict_region=strict, raw_text=rt)
            if sem not in seen or (gf.grounded and not seen[sem].grounded):
                seen[sem] = gf

        task.fields = list(seen.values())

        # Suppress exact bbox duplicates (same value + same bbox)
        n_suppressed = _suppress_duplicate_bboxes(task.fields)

        task.grounded_count  = sum(1 for f in task.fields if f.grounded)
        task.total_count     = len(task.fields)
        task.collision_count = _mark_collisions(task.fields) + n_suppressed
        print(f"    [grounding] {category}: "
              f"{task.grounded_count}/{task.total_count} grounded, "
              f"{n_suppressed} suppressed duplicates, "
              f"{task.collision_count} total collisions")
        return task

    def ground_task_yolo_views(
        self,
        category: str,
        parsed: dict,
        yolo_view_bboxes: list,
        fallback_region_hint_px=None,
    ):
        """
        YOLO-view-aware grounding for dimensions and GD&T.

        Each item in parsed carries a 'view_index' from the YOLO crop VLM run.
        We use the specific YOLO view bbox as region_hint so the grounding
        search is constrained to the correct view — eliminating cross-view
        collisions (e.g. '75' in view 1 and '75' in view 3 now get separate
        correctly-placed boxes instead of both landing on the same evidence hit).
        """
        if category == "title_block":
            return self.ground_title_block(parsed, fallback_region_hint_px)
        if category == "bom":
            return self.ground_bom(parsed, fallback_region_hint_px)

        strict = (category == "dimensions")

        # Build view_index map and raw_text map from parsed items
        list_key = "dimensions" if category == "dimensions" else "gdt"
        items_list = parsed.get(list_key, [])
        view_index_map: dict[int, int] = {}
        raw_text_map: dict[int, str] = {}
        for idx, item in enumerate(items_list if isinstance(items_list, list) else []):
            if isinstance(item, dict):
                if "view_index" in item:
                    try:
                        view_index_map[idx] = int(item["view_index"])
                    except (TypeError, ValueError):
                        pass
                rt = item.get("raw_text") or item.get("raw_text_original")
                if rt:
                    raw_text_map[idx] = str(rt)

        triples = _extract_fields(category, parsed)
        task    = GroundedTask(category=category)

        # Key = (semantic, view_index) so same value in different views
        # each get their own grounded slot
        seen_view: dict[tuple, GroundedField] = {}

        for _, fp, v in triples:
            sem = _semantic_key(fp)
            mo  = re.search(r"\[(\d+)\]", fp)
            item_idx = int(mo.group(1)) if mo else -1
            view_idx = view_index_map.get(item_idx, -1)
            view_key = (sem, view_idx)

            if view_key in seen_view and seen_view[view_key].grounded:
                continue

            if 0 <= view_idx < len(yolo_view_bboxes):
                region = yolo_view_bboxes[view_idx]
            else:
                region = fallback_region_hint_px

            rt = raw_text_map.get(item_idx)
            gf = self.ground_value(fp, v, category, region,
                                   strict_region=strict, raw_text=rt)
            if view_key not in seen_view or (gf.grounded and not seen_view[view_key].grounded):
                seen_view[view_key] = gf

        task.fields = list(seen_view.values())
        n_suppressed = _suppress_duplicate_bboxes(task.fields)
        task.grounded_count  = sum(1 for f in task.fields if f.grounded)
        task.total_count     = len(task.fields)
        task.collision_count = _mark_collisions(task.fields) + n_suppressed
        print(f"    [grounding] {category} (yolo-view-aware): "
              f"{task.grounded_count}/{task.total_count} grounded, "
              f"{n_suppressed} suppressed, {len(yolo_view_bboxes)} view(s)")
        return task


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_best_parsed(task_data: dict, category: str) -> dict:
    if not isinstance(task_data, dict): return {}
    order = {
        "title_block": ["crop_result","controlled_prompt","basic_prompt","full_page_result"],
        "dimensions":  ["controlled_prompt","basic_prompt"],
        "gdt":         ["controlled_prompt","basic_prompt"],
        "bom":         ["controlled_prompt","basic_prompt"],
        "notes":       ["controlled_prompt","basic_prompt"],
    }.get(category, ["controlled_prompt","basic_prompt"])
    for key in order:
        src = task_data.get(key, {})
        if isinstance(src, dict):
            parsed = src.get("parsed", {})
            if isinstance(parsed, dict) and parsed and "error" not in parsed:
                return parsed
    for tk in ["title_block","dimensions","gdt","bom","notes"]:
        if tk in task_data: return task_data
    return {}


TASK_CATEGORY_MAP = {
    "task1_title_block": "title_block",
    "task2_dimensions":  "dimensions",
    "task3_gdt":         "gdt",
    "task6_bom":         "bom",
    "task7_notes":       "notes",
}


def ground_all_tasks(task_results, evidence_store, region_hints=None):
    grounder     = GroundingEngine(evidence_store)
    region_hints = region_hints or {}
    grounded: dict[str, GroundedTask] = {}
    for task_key, category in TASK_CATEGORY_MAP.items():
        task_data = task_results.get(task_key)
        if not task_data: continue
        parsed = get_best_parsed(task_data, category)
        if not parsed: continue
        grounded[category] = grounder.ground_task(
            category, parsed, region_hints.get(category)
        )
    total = sum(t.grounded_count for t in grounded.values())
    print(f"    [grounding] Total grounded: {total}")
    return grounded