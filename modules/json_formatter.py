"""
modules/json_formatter.py
Format final extraction results as the full engineering drawing extraction schema.

Output schema matches:
  document_metadata | title_block | dimensions | gdt_pmi | summary
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


# ─────────────────────────────────────────────────────────────────────────────
# GD&T SYMBOL → NAME MAPPING
# ─────────────────────────────────────────────────────────────────────────────

_GDT_SYMBOL_NAMES: dict[str, str] = {
    "⌖": "position",
    "⊕": "position",
    "⊥": "perpendicularity",
    "⏊": "perpendicularity",
    "⏥": "flatness",
    "∥": "parallelism",
    "⌒": "profile of a surface",
    "◎": "concentricity",
    "○": "circularity",
    "⌭": "cylindricity",
    "↗": "angularity",
    "—": "straightness",
    "⌗": "straightness",
    "⊙": "circular runout",
    "⊿": "angularity",
    "▼": "surface roughness",
    "▽": "surface roughness",
}

_ANNOTATION_COLORS = {
    "dimension":    "blue",
    "tolerance":    "orange",
    "gdt_fcf":      "purple",
    "datum":        "purple",
    "gdt_pmi":      "purple",
    "needs_review": "red",
    "title_block":  "gray",
}

_ANNOTATION_LABELS = {
    "dimension":    "DIM",
    "tolerance":    "TOL",
    "gdt_fcf":      "GDT",
    "datum":        "DAT",
    "gdt_pmi":      "GDT",
    "needs_review": "REV",
    "title_block":  "TITLE_BLOCK",
}

_PREFIXES = {
    "dimension":    "DIM",
    "tolerance":    "TOL",
    "gdt_fcf":      "GDT",
    "datum":        "DAT",
    "needs_review": "REV",
}

_COUNTERS: dict[str, int] = {}


def _next_id(category: str) -> str:
    prefix = _PREFIXES.get(category, "ITEM")
    _COUNTERS[prefix] = _COUNTERS.get(prefix, 0) + 1
    return f"{prefix}-{_COUNTERS[prefix]:03d}"


def reset_counters():
    _COUNTERS.clear()


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _make_annotation(category: str, bbox_image: dict | None) -> dict:
    """Build annotation sub-object with color, label, bbox."""
    bbox = bbox_image or {}
    return {
        "color": _ANNOTATION_COLORS.get(category, "gray"),
        "label": _ANNOTATION_LABELS.get(category, "ITEM"),
        "bbox": {
            "x0": bbox.get("x0"),
            "y0": bbox.get("y0"),
            "x1": bbox.get("x1"),
            "y1": bbox.get("y1"),
        },
    }


def _resolve_status(conf: float, category: str) -> str:
    if category == "needs_review":
        return "uncertain"
    if conf >= 0.85:
        return "clear"
    if conf >= 0.60:
        return "needs_review"
    return "uncertain"


def _extract_nominal_and_tolerance(raw_item: dict) -> tuple[str | None, str | None]:
    """
    Pull nominal_value and tolerance from the parsed block or raw_text.
    Tolerances are kept separate from the nominal dimension.
    """
    parsed = raw_item.get("parsed", {})
    raw = raw_item.get("normalized_text") or raw_item.get("raw_text", "")

    nominal = None
    tolerance = None

    tol_type = parsed.get("type", "")

    if tol_type == "nominal_pm":
        nominal = parsed.get("nominal_value")
        tolerance = parsed.get("value")                # e.g. "±0.2"
    elif tol_type == "nominal_tol":
        nominal = parsed.get("nominal_value")
        upper = parsed.get("upper_tolerance", "")
        lower = parsed.get("lower_tolerance", "")
        tolerance = f"{upper}/{lower}" if upper or lower else None
    elif tol_type == "plus_minus":
        # Two possible schemas:
        #  (a) rule_classifier:  {value: "±0.2"}                        — value = tolerance string
        #  (b) VLM (NVIDIA):     {value: "84.7", tolerance: "0.2"}      — value = nominal
        v = parsed.get("value")
        t = parsed.get("tolerance")
        if t is not None and t != "":
            # Shape (b): VLM — value is nominal, tolerance is separate
            nominal = parsed.get("nominal_value") or v
            tolerance = f"±{t}" if isinstance(t, (int, float)) or (isinstance(t, str) and not t.startswith(("±", "+", "-"))) else t
        else:
            # Shape (a): rule classifier
            tolerance = v
            m = re.search(r'(\d+\.?\d*)\s*[+±]', raw)
            nominal = parsed.get("nominal_value") or (m.group(1) if m else None)
    elif tol_type == "upper_lower":
        upper = parsed.get("upper_tolerance", "")
        lower = parsed.get("lower_tolerance", "")
        tolerance = f"{upper}/{lower}" if upper or lower else None
    elif tol_type == "upper_zero_lower":
        tolerance = f"+0/{parsed.get('lower_tolerance', '')}"
    elif tol_type in ("upper_only", "lower_only"):
        tolerance = parsed.get("value")
    else:
        # Dimension — value is nominal
        nominal = parsed.get("value") or parsed.get("nominal_value")

    # Fallback: pull first number as nominal if still None
    if nominal is None and tol_type not in (
        "plus_minus", "upper_lower", "upper_only", "lower_only",
        "upper_zero_lower", "nominal_pm", "nominal_tol"
    ):
        m = re.search(r'(\d+\.?\d*)', raw)
        if m:
            nominal = m.group(1)

    return nominal, tolerance


def _classify_dim_type(raw_item: dict) -> str:
    raw = raw_item.get("normalized_text") or raw_item.get("raw_text", "")
    parsed_type = raw_item.get("parsed", {}).get("type", "")
    if parsed_type in ("diameter",):
        return "diameter"
    if parsed_type in ("radius",):
        return "radius"
    if parsed_type in ("angle",):
        return "angle"
    if parsed_type in ("thickness",):
        return "thickness"
    if re.search(r'[Øø⌀]', raw):
        return "diameter"
    if re.match(r'^\s*R\s*\d', raw, re.IGNORECASE):
        return "radius"
    if re.search(r'°', raw):
        return "angle"
    if re.search(r'\bTHK\b', raw, re.IGNORECASE):
        return "thickness"
    if parsed_type in ("linear", "typical", "thru_hole"):
        return "linear"
    return "linear"


def _extract_gdt_fields(raw_item: dict) -> dict:
    """Extract symbol, symbol_name, tolerance_value, datum_references from GD&T item."""
    parsed = raw_item.get("parsed", {})
    raw = raw_item.get("normalized_text") or raw_item.get("raw_text", "")

    # Symbol character
    symbol = parsed.get("symbol")
    if not symbol:
        for ch in raw:
            if ch in _GDT_SYMBOL_NAMES:
                symbol = ch
                break

    symbol_name = _GDT_SYMBOL_NAMES.get(symbol or "", None)

    # Tolerance value
    tolerance_value = parsed.get("tolerance")
    if not tolerance_value:
        m = re.search(r'[Øø⌀]?\s*(\d+\.?\d*)', raw)
        if m:
            tolerance_value = m.group(1)

    # Datum references (uppercase A-Z in context)
    datum_refs = parsed.get("datums") or []
    if not datum_refs:
        # Extract uppercase letters that look like datum refs (not at start of sentence)
        datum_refs = re.findall(r'(?<=[|\s])([A-Z])(?=[|\s]|$)', raw)

    # Determine parsing_status
    if symbol and tolerance_value and datum_refs:
        parsing_status = "exact"
    elif symbol and tolerance_value:
        parsing_status = "partial"
    else:
        parsing_status = "uncertain"

    return {
        "symbol": symbol,
        "symbol_name": symbol_name,
        "tolerance_value": tolerance_value,
        "datum_references": datum_refs,
        "parsing_status": parsing_status,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC FORMAT FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def format_item(
    raw_item: dict,
    page_num: int = 1,
    view_id: str | None = None,
) -> dict:
    """
    Convert a raw pipeline item to the legacy item-based schema.
    Kept for backward compatibility with pipeline internal use.
    """
    cat = raw_item.get("category", "needs_review")
    item_id = _next_id(cat)
    conf = float(raw_item.get("confidence", 0.5))
    status = _resolve_status(conf, cat)

    src = raw_item.get("source", {})
    source = {
        "ocr":          src.get("ocr", False),
        "vlm":          src.get("vlm", False),
        "rule_engine":  src.get("rule_engine", src.get("rule", False)),
        "yolo":         src.get("yolo", False),
    }

    return {
        "id":              item_id,
        "page":            page_num,
        "view_id":         view_id,
        "category":        cat,
        "raw_text":        raw_item.get("raw_text", ""),
        "normalized_text": raw_item.get("normalized_text", raw_item.get("raw_text", "")),
        "parsed":          raw_item.get("parsed", {}),
        "bbox_image":      raw_item.get("bbox_image", {"x0": None, "y0": None, "x1": None, "y1": None}),
        "bbox_pdf":        raw_item.get("bbox_pdf",   {"x0": None, "y0": None, "x1": None, "y1": None}),
        "confidence":      round(conf, 4),
        "status":          status,
        "source":          source,
        "annotation":      _make_annotation(cat, raw_item.get("bbox_image")),
    }


def build_full_schema(
    document_name: str,
    page_count: int,
    all_items: list[dict],
    title_block_data: dict | None = None,
    processing_flags: dict | None = None,
    notes: list[str] | None = None,
) -> dict:
    """
    Build the full engineering drawing extraction schema:
      document_metadata | title_block | dimensions | gdt_pmi | summary
    """
    processing = processing_flags or {}

    # ── document_metadata ────────────────────────────────────────────────────
    document_metadata = {
        "file_name": document_name,
        "page_number": 1,
        "extraction_status": "completed",
        "processing_method": {
            "pdf_text_extraction": processing.get("pdf_text_extraction", True),
            "ocr_used":            processing.get("ocr_used", False),
            "yolo_used":           processing.get("yolo_used", False),
            "vlm_used":            processing.get("vlm_used", False),
            "rule_engine_used":    processing.get("rule_engine_used", True),
        },
        "notes": notes or [],
    }

    # ── title_block ───────────────────────────────────────────────────────────
    tb = title_block_data or {}
    # Get all dynamic fields extracted (strip private keys starting with _)
    dynamic_fields = {
        k: v for k, v in tb.get("fields", {}).items()
        if not k.startswith("_") and v not in (None, "", "null", "NULL")
    }
    # Count filled fields for status
    filled = len(dynamic_fields) if dynamic_fields else sum(1 for v in [
        tb.get("part_number"), tb.get("drawing_number"), tb.get("revision"),
        tb.get("material"), tb.get("units"), tb.get("scale"), tb.get("sheet_number")
    ] if v)
    if filled >= 6:
        tb_status = "clear"
    elif filled >= 2:
        tb_status = "partial"
    else:
        tb_status = "uncertain"

    # Build title_block: include ALL dynamic fields + legacy fixed keys for compatibility
    title_block: dict = {}
    # First add dynamic fields (all of them)
    title_block.update(dynamic_fields)
    # Ensure legacy fields are always present (may be overwritten by dynamic fields above)
    title_block["part_number"]    = dynamic_fields.get("part_number")    or tb.get("part_number")
    title_block["drawing_number"] = dynamic_fields.get("drawing_number") or tb.get("drawing_number")
    title_block["revision"]       = dynamic_fields.get("revision")       or tb.get("revision")
    title_block["material"]       = dynamic_fields.get("material")       or tb.get("material")
    title_block["units"]          = dynamic_fields.get("units")          or tb.get("units", "mm")
    title_block["scale"]          = dynamic_fields.get("scale")          or tb.get("scale")
    title_block["sheet_number"]   = dynamic_fields.get("sheet_number")   or tb.get("sheet_number")
    title_block["status"]         = tb.get("status") or tb_status
    title_block["fields_count"]   = filled
    title_block["annotation"] = {
        "color": "gray",
        "label": "TITLE_BLOCK",
        "bbox": {
            "x0": tb.get("bbox_x0"),
            "y0": tb.get("bbox_y0"),
            "x1": tb.get("bbox_x1"),
            "y1": tb.get("bbox_y1"),
        },
    }

    # ── dimensions (includes tolerance items merged into dimensions) ──────────
    dimension_items = []
    tolerance_items = []
    gdt_items = []
    datum_items = []
    uncertain_count = 0

    for item in all_items:
        cat = item.get("category", "needs_review")
        conf = float(item.get("confidence", 0.5))
        status = _resolve_status(conf, cat)

        if status == "uncertain" or cat == "needs_review":
            uncertain_count += 1

        bbox = item.get("bbox_image")

        if cat == "dimension":
            nominal, tol = _extract_nominal_and_tolerance(item)
            dim_type = _classify_dim_type(item)
            dimension_items.append({
                "raw_text":     item.get("raw_text", ""),
                "nominal_value": nominal,
                "tolerance":    tol,
                "unit":         item.get("parsed", {}).get("unit", "mm"),
                "type":         dim_type,
                "status":       status,
                "annotation":   _make_annotation("dimension", bbox),
            })

        elif cat == "tolerance":
            # Tolerance-only items: attach as standalone dimension entry
            nominal, tol = _extract_nominal_and_tolerance(item)
            if tol:
                dimension_items.append({
                    "raw_text":     item.get("raw_text", ""),
                    "nominal_value": nominal,
                    "tolerance":    tol,
                    "unit":         item.get("parsed", {}).get("unit", "mm"),
                    "type":         "tolerance",
                    "status":       status,
                    "annotation":   _make_annotation("tolerance", bbox),
                })

        elif cat in ("gdt_fcf",):
            gdt_fields = _extract_gdt_fields(item)
            gdt_items.append({
                "raw_text":        item.get("raw_text", ""),
                "symbol":          gdt_fields["symbol"],
                "symbol_name":     gdt_fields["symbol_name"],
                "tolerance_value": gdt_fields["tolerance_value"],
                "datum_references": gdt_fields["datum_references"],
                "confidence":      "high" if conf >= 0.90 else ("medium" if conf >= 0.70 else "low"),
                "parsing_status":  gdt_fields["parsing_status"],
                "annotation":      _make_annotation("gdt_fcf", bbox),
            })

        elif cat == "datum":
            label = item.get("parsed", {}).get("label", item.get("raw_text", ""))
            gdt_items.append({
                "raw_text":        item.get("raw_text", ""),
                "symbol":          None,
                "symbol_name":     "datum",
                "tolerance_value": None,
                "datum_references": [label] if label else [],
                "confidence":      "high" if conf >= 0.90 else ("medium" if conf >= 0.70 else "low"),
                "parsing_status":  "exact" if conf >= 0.85 else "partial",
                "annotation":      _make_annotation("datum", bbox),
            })

        elif cat == "needs_review":
            # Keep as dimension entries with status uncertain
            dimension_items.append({
                "raw_text":     item.get("raw_text", ""),
                "nominal_value": None,
                "tolerance":    None,
                "unit":         "mm",
                "type":         "unknown",
                "status":       "uncertain",
                "annotation":   _make_annotation("needs_review", bbox),
            })

    # ── summary ───────────────────────────────────────────────────────────────
    summary = {
        "title_block_fields_extracted": filled,
        "dimensions_extracted":         len(dimension_items),
        "gdt_pmi_extracted":            len(gdt_items),
        "uncertain_items":              uncertain_count,
        "total_items":                  len(all_items),
    }

    return {
        "document_metadata": document_metadata,
        "title_block":       title_block,
        "dimensions":        dimension_items,
        "gdt_pmi":           gdt_items,
        "summary":           summary,
    }


def build_output_json(
    document_name: str,
    page_count: int,
    pages_data: list[dict],
    processing_flags: dict | None = None,
    title_block_data: dict | None = None,
    notes: list[str] | None = None,
) -> dict:
    """
    Primary output builder — produces the full schema.
    Also embeds per-page item list with bbox_image/bbox_pdf for annotation engine.
    """
    processing = processing_flags or {}
    all_items: list[dict] = []
    for pd in pages_data:
        all_items.extend(pd.get("items", []))

    # Build full schema
    full = build_full_schema(
        document_name=document_name,
        page_count=page_count,
        all_items=all_items,
        title_block_data=title_block_data,
        processing_flags=processing_flags,
        notes=notes,
    )

    # Append raw pages for annotation engine (contains bbox_image / bbox_pdf)
    full["pages"] = pages_data
    full["legend"] = {
        "dimension":    "blue",
        "tolerance":    "orange",
        "gdt_fcf":      "purple",
        "datum":        "purple",
        "needs_review": "red",
    }

    return full


def save_json(data: dict, output_path: str | Path) -> str:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(output_path)
