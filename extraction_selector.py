"""
extraction_selector.py  v2
==========================
FIXES vs v1
-----------
FIX 1  company_name = None despite basic_prompt having it
       Old scorer only counted non-null field count and penalised hallucination risk.
       company_name in basic scored lower than crop because basic had "high" risk.
       New scorer adds a CRITICAL_FIELDS bonus — extra points for each critical
       title-block field that is non-null. This outweighs the hallucination penalty
       when the crop source is missing important values.

FIX 2  GD&T scorer should penalise missing position symbols
       Added a bonus for GD&T entries with meaningful symbols (⊕ ⊥ ⏥).
       Penalised entries where ALL symbols are wrong (∥ for position etc.).

FIX 3  BOM hallucination detection improved
       Added detection for single-row BOM where all non-null fields
       match title-block keyword patterns.
"""

from __future__ import annotations
import re
from typing import Any, Optional


# ─────────────────────────────────────────────────────────────────────────────
# GD&T content detection
# ─────────────────────────────────────────────────────────────────────────────

_GDT_SYMBOLS    = set("⊥∥—○⊕↗⌒⌭⌀⏥⌖⌗◎")
_GOOD_GDT_SYMS  = set("⊥⊕⏥—○⌭↗⌒◎⌖")    # symbols we actually want to find
_DATUM_PATTERN  = re.compile(r"^[\d.]+\s+[A-Z](\s+[A-Z])*$")
_ANGLE_MIXED    = re.compile(r"\d+\.?\d*°")


def _is_gdt_content(value: str) -> bool:
    v = str(value).strip()
    if any(c in v for c in _GDT_SYMBOLS): return True
    if _DATUM_PATTERN.match(v): return True
    if re.match(r"^[\d.]+\s+[A-Z]$", v): return True
    return False


def _is_plain_dimension(value: str) -> bool:
    v = str(value).strip()
    if re.match(r"^[\d]+\.?\d*$", v): return True
    if re.match(r"^[\d]+\.?\d*°$", v): return True
    if re.match(r"^[\d.]+\s*(THK|TYP|typ|thk|mm|MM)$", v): return True
    if re.match(r"^R[\d.]+(\s+TYP)?$", v, re.IGNORECASE): return True
    return False


def _is_gdt_hallucination(entry: dict) -> bool:
    raw = str(entry.get("raw_text") or "")
    sym = str(entry.get("symbol") or "")
    tol = str(entry.get("tolerance") or "")
    if _ANGLE_MIXED.search(raw) and "°" in tol: return True
    if "°" in sym: return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# CRITICAL FIELDS for source scoring
# ─────────────────────────────────────────────────────────────────────────────

# Fields that MUST be present for a title block to be useful
_TB_CRITICAL = {
    "part_number":      15,
    "description":      10,
    "material":         8,
    "material_standard":8,
    "drawn_by":         6,
    "company_name":     6,
    "weight":           5,
    "volume":           5,
    "scale":            4,
    "sheet_number":     4,
}


# ─────────────────────────────────────────────────────────────────────────────
# QUALITY SCORER
# ─────────────────────────────────────────────────────────────────────────────

def _count_non_null(parsed: dict) -> int:
    if not isinstance(parsed, dict): return 0
    n = 0
    for v in parsed.values():
        if isinstance(v, dict):    n += _count_non_null(v)
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, dict): n += _count_non_null(item)
                elif item is not None:     n += 1
        elif v is not None: n += 1
    return n


def score_source(
    parsed: dict,
    category: str,
    json_valid: bool = True,
    hallucination_risk: str = "unknown",
) -> float:
    if not json_valid or not isinstance(parsed, dict) or "error" in parsed:
        return -1.0

    score = 0.0
    nn = _count_non_null(parsed)
    score += nn * 1.5   # reduced from 2.0 so critical field bonus matters more

    risk_penalty = {"low": 0, "moderate": -5, "high": -15, "unknown": -1}
    score += risk_penalty.get(hallucination_risk, -1)

    if category == "dimensions":
        dims  = parsed.get("dimensions", []) or []
        score += min(len(dims), 25) * 2.5
        contam = sum(1 for d in dims
                     if isinstance(d, dict) and _is_gdt_content(str(d.get("raw_text") or "")))
        score -= contam * 6.0

    elif category == "gdt":
        gdt_n = len(parsed.get("gdt", []) or [])
        weld_n= len(parsed.get("weld_symbols", []) or [])
        surf_n= len(parsed.get("surface_finish", []) or [])
        score += (gdt_n + weld_n + surf_n) * 3.0
        gdt_items = parsed.get("gdt", []) or []
        halluc = sum(1 for g in gdt_items
                     if isinstance(g, dict) and _is_gdt_hallucination(g))
        score -= halluc * 10.0
        # FIX 2: bonus for entries with valid GD&T symbols
        good_syms = sum(
            1 for g in gdt_items
            if isinstance(g, dict) and any(c in str(g.get("symbol","")) for c in _GOOD_GDT_SYMS)
        )
        score += good_syms * 5.0

    elif category == "bom":
        bom_rows = parsed.get("bom", []) or []
        score += len(bom_rows) * 4.0
        flagged = sum(1 for r in bom_rows
                      if isinstance(r, dict) and r.get("part_number_flagged"))
        score -= flagged * 8.0

    elif category == "notes":
        notes_n = len(parsed.get("notes", []) or [])
        score += notes_n * 5.0

    elif category == "title_block":
        tb = parsed.get("title_block", {}) or {}
        # FIX 1: bonus for each critical field that is non-null
        for field, pts in _TB_CRITICAL.items():
            if tb.get(field) is not None and not tb.get(f"{field}_flagged"):
                score += pts
        # Legacy bonus for all non-null
        non_null_count = sum(1 for k,v in tb.items()
                             if not k.endswith("_flagged") and not k.endswith("_original")
                             and v is not None)
        score += non_null_count * 1.0

    return score


# ─────────────────────────────────────────────────────────────────────────────
# EXTRACTION SELECTOR
# ─────────────────────────────────────────────────────────────────────────────

class ExtractionSelector:

    SOURCE_KEYS = {
        "title_block": ["crop_result", "controlled_prompt", "basic_prompt",
                        "full_page_result"],
        "dimensions":  ["controlled_prompt", "basic_prompt"],
        "gdt":         ["controlled_prompt", "basic_prompt"],
        "bom":         ["controlled_prompt", "basic_prompt"],
        "notes":       ["controlled_prompt", "basic_prompt"],
    }

    TASK_MAP = {
        "task1_title_block": "title_block",
        "task2_dimensions":  "dimensions",
        "task3_gdt":         "gdt",
        "task6_bom":         "bom",
        "task7_notes":       "notes",
    }

    def __init__(self, task_results: dict):
        self.task_results = task_results
        self._best_cache: dict[str, dict] = {}

    def _get_parsed(self, task_key: str, src_key: str):
        task = self.task_results.get(task_key, {})
        if not isinstance(task, dict): return {}, False, "unknown"
        src = task.get(src_key, {})
        if not isinstance(src, dict): return {}, False, "unknown"
        parsed    = src.get("parsed", {})
        json_valid= bool(src.get("json_valid", False))
        hc        = src.get("hallucination_check", {}) or {}
        hall_risk = hc.get("hallucination_risk", "unknown")
        if not isinstance(parsed, dict): return {}, False, "unknown"
        return parsed, json_valid, hall_risk

    def best_parsed(self, category: str) -> dict:
        if category in self._best_cache:
            return self._best_cache[category]
        task_key = next((tk for tk,cat in self.TASK_MAP.items() if cat==category), None)
        if not task_key: return {}
        sources = self.SOURCE_KEYS.get(category, ["controlled_prompt","basic_prompt"])
        best_score = -999.0
        best_parsed = {}
        for src_key in sources:
            parsed, jv, hr = self._get_parsed(task_key, src_key)
            if not parsed or "error" in parsed: continue
            sc = score_source(parsed, category, jv, hr)
            print(f"    [selector] {category}/{src_key}: score={sc:.1f} "
                  f"nn={_count_non_null(parsed)} jv={jv} hr={hr}")
            if sc > best_score:
                best_score = sc; best_parsed = parsed
        self._best_cache[category] = best_parsed
        print(f"    [selector] → best for {category}: score={best_score:.1f}")
        return best_parsed

    def all_best_parsed(self) -> dict[str, dict]:
        return {cat: self.best_parsed(cat) for cat in self.TASK_MAP.values()}

    def decontaminate(self) -> dict[str, dict]:
        import copy
        result = {}
        # FIX 4 REVISED: for title_block, merge crop + basic sources
        # to capture fields each source uniquely provides
        task1 = self.task_results.get("task1_title_block", {})
        crop_tb_parsed  = task1.get("crop_result", {}).get("parsed", {}) or {}
        basic_tb_parsed = task1.get("basic_prompt", {}).get("parsed", {}) or {}
        merged_tb = merge_title_block_sources(crop_tb_parsed, basic_tb_parsed)
        result["title_block"] = copy.deepcopy(merged_tb) if merged_tb.get("title_block") else copy.deepcopy(self.best_parsed("title_block"))

        for cat in ["dimensions","gdt","bom","notes"]:
            result[cat] = copy.deepcopy(self.best_parsed(cat))

        # Clean dims — remove GD&T contamination
        dims = result.get("dimensions",{}).get("dimensions",[]) or []
        clean_dims = []
        removed_dims = []
        for dim in dims:
            if not isinstance(dim, dict): continue
            raw = str(dim.get("raw_text") or "")
            if _is_gdt_content(raw):
                removed_dims.append(raw)
            else:
                clean_dims.append(dim)
        if "dimensions" in result.get("dimensions",{}):
            result["dimensions"]["dimensions"] = clean_dims
        if removed_dims:
            print(f"    [decontam] Removed {len(removed_dims)} GD&T entries "
                  f"from dimensions: {removed_dims}")

        # Clean GD&T — remove hallucinations and plain dimensions
        gdt_entries = result.get("gdt",{}).get("gdt",[]) or []
        clean_gdt = []
        removed_gdt = []
        for g in gdt_entries:
            if not isinstance(g, dict): continue
            if _is_gdt_hallucination(g):
                removed_gdt.append(f"halluc:{g.get('raw_text')}")
                continue
            sym    = str(g.get("symbol") or "")
            datums = g.get("datums") or []
            tol    = str(g.get("tolerance") or "")
            if not datums and not sym and _is_plain_dimension(tol):
                removed_gdt.append(f"plain_dim:{g.get('raw_text')}")
                continue
            clean_gdt.append(g)
        if "gdt" in result.get("gdt",{}):
            result["gdt"]["gdt"] = clean_gdt
        if removed_gdt:
            print(f"    [decontam] Removed {len(removed_gdt)} GD&T entries: {removed_gdt}")

        # BOM hallucination suppression
        bom_rows = result.get("bom",{}).get("bom",[]) or []
        if bom_rows and _bom_is_hallucinated(bom_rows):
            print(f"    [decontam] BOM suppressed as hallucination")
            result["bom"]["bom"] = []
            result["bom"]["_suppressed_as_hallucination"] = True

        # Normalise note numbers
        notes = result.get("notes",{}).get("notes",[]) or []
        for note in notes:
            if isinstance(note, dict) and note.get("number") is None:
                text = str(note.get("text") or "")
                mo = re.match(r"^(\d+)[.)]\s+", text)
                if mo:
                    note["number"] = int(mo.group(1))
                    note["text"]   = text[mo.end():].strip()

        return result


def _bom_is_hallucinated(rows: list[dict]) -> bool:
    if not rows: return False
    title_kw = {"tolerance","please refer","inspection flag","supplier","for unspecified"}
    for row in rows:
        remarks = str(row.get("remarks") or "").lower()
        if any(kw in remarks for kw in title_kw): return True
    all_pn_null = all(
        row.get("part_number") is None or row.get("part_number_flagged")
        for row in rows
    )
    if all_pn_null:
        for row in rows:
            desc = str(row.get("description") or "")
            if re.search(r"\d{5,}|[A-Z]+_[A-Z]+", desc): return False
        return True
    return False

# ─────────────────────────────────────────────────────────────────────────────
# TITLE BLOCK SOURCE MERGER
# ─────────────────────────────────────────────────────────────────────────────

def merge_title_block_sources(crop_parsed: dict, basic_parsed: dict) -> dict:
    """
    Merge two title block parsed dicts: prefer crop (lower hallucination),
    fall back to basic for null fields.

    This gives the best of both worlds:
    - crop provides precise values like part_number, material, material_standard
    - basic fills in fields the crop missed like company_name, sheet_size

    Returns a merged title_block dict.
    """
    import copy
    crop_tb  = (crop_parsed  or {}).get("title_block", crop_parsed  or {})
    basic_tb = (basic_parsed or {}).get("title_block", basic_parsed or {})

    if not isinstance(crop_tb, dict):  crop_tb  = {}
    if not isinstance(basic_tb, dict): basic_tb = {}

    all_keys = set(list(crop_tb.keys()) + list(basic_tb.keys()))
    merged = {}

    for k in all_keys:
        if k.endswith("_flagged") or k.endswith("_original"):
            continue
        cv = crop_tb.get(k)
        bv = basic_tb.get(k)

        # Use crop unless it's null or flagged
        if cv is not None and not crop_tb.get(f"{k}_flagged"):
            merged[k] = cv
        elif bv is not None and not basic_tb.get(f"{k}_flagged"):
            merged[k] = bv
        else:
            merged[k] = None

    return {"title_block": merged}