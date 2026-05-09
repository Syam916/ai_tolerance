"""
Engineering Drawing Extractor — v4  (Evidence-Grounded Pipeline)
=================================================================

WHAT CHANGED FROM v3
--------------------
The core change is a new 3-stage pre/post VLM pipeline:

  STAGE 0 (NEW) — Build coordinate evidence layer
      pdf_page → extract every word/line/block with pixel bboxes
      → EvidenceStore

  STAGE 1 (unchanged) — VLM extraction
      Image crops + prompts → LLaMA 3 90B → parsed JSON per task

  STAGE 2 (NEW) — Immediate grounding after each task
      parsed field value → EvidenceStore.best_match()
      → GroundedField(value, bbox_px, source, confidence)

  STAGE 3 (simplified) — Direct annotation
      GroundedField.bbox_px → draw box
      No re-search, no clustering, no dedup

This removes the complex re-search logic from annotation_engine.py and
gives every extracted field a precise pixel coordinate stored in the task JSON.

RESULT STRUCTURE CHANGE
-----------------------
Each task JSON now has a "grounding" key alongside "controlled_prompt":

  task1_title_block.json
    ├── controlled_prompt.parsed      (VLM output, same as before)
    ├── crop_result.parsed            (same as before)
    └── grounding                     ← NEW
          ├── category: "title_block"
          ├── grounded_count: 14
          ├── total_count: 16
          └── fields: [
                { field, value, bbox_px, bbox_source, confidence, grounded },
                ...
              ]

Usage:
    python engineering_drawing_extractor_v4.py --pdf drawing.pdf
    python engineering_drawing_extractor_v4.py --pdf drawing.pdf --dpi 300
    python engineering_drawing_extractor_v4.py --pdf drawing.pdf --runs 3
    python engineering_drawing_extractor_v4.py --pdf drawing.pdf --page 0

Requirements:
    pip install pymupdf pillow

New modules required (same folder):
    coordinate_evidence.py
    grounding_engine.py
    annotation_engine_v2.py

NVIDIA API key:
    Windows : set NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxx
    Linux   : export NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxx
"""

import argparse
import base64
import copy
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import fitz           # PyMuPDF
from PIL import Image
import io

# ── New modules ───────────────────────────────────────────────────────────────
from coordinate_evidence import build_evidence_store, filter_evidence_store_to_regions
from grounding_engine import (
    GroundingEngine,
    GroundedTask,
    ground_all_tasks,
    get_best_parsed,
    TASK_CATEGORY_MAP,
)
from annotation_engine_v2 import run_direct_annotation
from region_detector import RegionDetector           # dynamic layout
from extraction_selector import ExtractionSelector   # scored source picker


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  (unchanged from v3)
# ─────────────────────────────────────────────────────────────────────────────

NVIDIA_API_KEY  = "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"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
VISION_MODEL_ID = "meta/llama-3.2-90b-vision-instruct"

DEFAULT_DPI_LIST = [300, 600]
MAX_IMAGE_PX     = 1120
MAX_GDT_IMAGE_PX = 1568    # Higher resolution for GD&T — preserves small symbols (⊕ ⊥ etc.)
MAX_TOKENS       = 4096

SYSTEM_MESSAGE = (
    "You are a precision engineering drawing parser. "
    "You ONLY respond with valid JSON — no markdown, no bullet points, "
    "no explanations, no text before or after the JSON object. "
    "If a field is not visible or cannot be read, return null for that field. "
    "Never guess or infer values not explicitly visible in the drawing. "
    "Never return empty strings — use null for absent values."
)

CROP_PRESETS = {
    "bottom_right": {
        "title_block":       (0.60, 0.78, 1.00, 1.00),
        "dimension_cluster": (0.00, 0.15, 0.75, 0.82),
        "gdt_region":        (0.10, 0.10, 0.90, 0.85),
        "bom_region":        (0.50, 0.00, 1.00, 0.25),
    },
    "bottom_left": {
        "title_block":       (0.00, 0.78, 0.40, 1.00),
        "dimension_cluster": (0.00, 0.15, 0.75, 0.82),
        "gdt_region":        (0.10, 0.10, 0.90, 0.85),
        "bom_region":        (0.00, 0.00, 0.50, 0.25),
    },
    "top_right": {
        "title_block":       (0.60, 0.00, 1.00, 0.22),
        "dimension_cluster": (0.00, 0.20, 0.75, 0.90),
        "gdt_region":        (0.10, 0.20, 0.90, 0.90),
        "bom_region":        (0.50, 0.22, 1.00, 0.50),
    },
}
DEFAULT_CROP_PRESET = "bottom_right"


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT FOLDER HELPERS  (unchanged from v3)
# ─────────────────────────────────────────────────────────────────────────────

def make_output_dirs(drawing_id: str, dpi_list: list,
                     output_root: Path | None = None) -> dict:
    root = output_root if output_root is not None else Path.cwd()
    base = root / f"{drawing_id}_results"
    base.mkdir(parents=True, exist_ok=True)
    paths = {"base": base}
    for dpi in dpi_list:
        dpi_dir = base / f"dpi_{dpi}"
        dpi_dir.mkdir(exist_ok=True)
        paths[f"dpi_{dpi}"] = dpi_dir
    print(f"\n  Output folder: {base.resolve()}")
    return paths


def save_task_json(out_dir: Path, filename: str, data: dict):
    filepath = out_dir / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"    [saved] {filepath}")


def combine_dpi_task_jsons(dpi_dir: Path, dpi: int, drawing_id: str) -> dict:
    task_names = [
        "task1_title_block", "task2_dimensions", "task3_gdt",
        "task4_fullpage_vs_crop", "task5_reliability",
        "task6_bom", "task7_notes",
    ]
    combined = {"drawing_id": drawing_id, "dpi": dpi,
                "source_folder": str(dpi_dir), "tasks": {}}
    for tn in task_names:
        fp = dpi_dir / f"{tn}.json"
        if fp.exists():
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    combined["tasks"][tn] = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                combined["tasks"][tn] = {"error": str(e)}
    out_path = dpi_dir / f"dpi_{dpi}_all.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    print(f"    [saved] {out_path}")
    return combined


def combine_all_dpis(out_base: Path, dpi_list: list, drawing_id: str) -> dict:
    combined = {"drawing_id": drawing_id, "model": VISION_MODEL_ID, "dpi_results": {}}
    for dpi in dpi_list:
        all_path = out_base / f"dpi_{dpi}" / f"dpi_{dpi}_all.json"
        if all_path.exists():
            try:
                with open(all_path, "r", encoding="utf-8") as f:
                    combined["dpi_results"][f"dpi_{dpi}"] = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                combined["dpi_results"][f"dpi_{dpi}"] = {"error": str(e)}
    out_path = out_base / "combined_all.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    print(f"  [saved] {out_path}")
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# PDF → IMAGE HELPERS  (unchanged from v3)
# ─────────────────────────────────────────────────────────────────────────────

def pdf_page_to_image(pdf_path: str, page_index: int = 0,
                      dpi: int = 300) -> Image.Image:
    doc  = fitz.open(pdf_path)
    page = doc[page_index]
    zoom = dpi / 72.0
    mat  = fitz.Matrix(zoom, zoom)
    pix  = page.get_pixmap(matrix=mat, alpha=False)
    img  = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img


def get_page_count(pdf_path: str) -> int:
    doc = fitz.open(pdf_path)
    n   = len(doc)
    doc.close()
    return n


def resize_if_needed(img: Image.Image, max_px: int = MAX_IMAGE_PX) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_px:
        return img
    scale = max_px / longest
    nw, nh = int(w * scale), int(h * scale)
    print(f"    [resize] {w}x{h} -> {nw}x{nh}")
    return img.resize((nw, nh), Image.LANCZOS)


def image_to_base64(img: Image.Image, max_px: int = MAX_IMAGE_PX) -> str:
    img = resize_if_needed(img, max_px)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def save_crop_png(crop: Image.Image, crop_dir, filename: str) -> str | None:
    """Save a PIL crop to disk as PNG for debugging / inspection. Returns path or None."""
    if crop_dir is None:
        return None
    crop_dir = Path(crop_dir)
    crop_dir.mkdir(parents=True, exist_ok=True)
    filepath = crop_dir / filename
    crop.save(str(filepath), format="PNG")
    print(f"    [crop_saved] {filepath.name}  ({crop.size[0]}x{crop.size[1]}px)")
    return str(filepath)


def crop_image(img: Image.Image, region: tuple) -> Image.Image:
    w, h   = img.size
    left   = int(region[0] * w);  top    = int(region[1] * h)
    right  = int(region[2] * w);  bottom = int(region[3] * h)
    return img.crop((left, top, right, bottom))


def extract_plain_text(pdf_path: str, page_index: int = 0) -> str:
    doc  = fitz.open(pdf_path)
    page = doc[page_index]
    text = page.get_text("text")
    doc.close()
    return text


def extract_default_unit(pdf_text: str) -> str | None:
    upper = pdf_text.upper()
    if any(x in upper for x in ("ALL DIMNS ARE IN MM", "DIMENSIONS IN MM", "UNITS: MM")):
        return "MM"
    if any(x in upper for x in ("ALL DIMNS ARE IN INCH", "DIMENSIONS IN INCH", "UNITS: INCH")):
        return "INCH"
    m = re.search(r"UNITS\s*[:\-]\s*(MM|INCH|IN\b|MILLIMETER)", upper)
    if m:
        return "MM" if m.group(1) in ("MM", "MILLIMETER") else "INCH"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# CROP → PIXEL REGION CONVERTER
# ─────────────────────────────────────────────────────────────────────────────

def crop_fraction_to_px(region_frac: tuple, img_w: int, img_h: int) -> tuple:
    """Convert a (0-1, 0-1, 0-1, 0-1) fraction crop to pixel bbox."""
    x0 = int(region_frac[0] * img_w)
    y0 = int(region_frac[1] * img_h)
    x1 = int(region_frac[2] * img_w)
    y1 = int(region_frac[3] * img_h)
    return (x0, y0, x1, y1)


def build_region_hints(crop_regions: dict, img_w: int, img_h: int) -> dict:
    """
    Convert the crop-preset fractions to pixel bboxes for grounding.
    Returns a dict: category → bbox_px.

    FIX (v4 → v4.1): Dimensions and GD&T now use the FULL DRAWING BODY region
    instead of the narrow dimension_cluster fraction.

    Root cause of old bug: the crop_preset "dimension_cluster" only covered
    x=0.00-0.75, cutting off all right-side dimensions (4.5, 33, 5.5, 150°,
    120°, R5 TYP, 8.3 etc. that appear in the right portion of many drawings).

    Drawing-body region: full page MINUS title block and BOM areas.
    For bottom_right layout: x=0.00-0.96, y=0.03-0.78
    """
    # Fixed fields — use crop preset fractions directly
    mapping_fixed = {
        "title_block": crop_regions.get("title_block"),
        "bom":         crop_regions.get("bom_region"),
    }
    hints = {}
    for cat, frac in mapping_fixed.items():
        if frac:
            hints[cat] = crop_fraction_to_px(frac, img_w, img_h)

    # Determine title block top boundary to use as drawing body bottom
    tb_frac = crop_regions.get("title_block", (0.60, 0.78, 1.00, 1.00))
    tb_y_top = tb_frac[1]  # fraction of page height where title block starts

    # Determine BOM right boundary to use as drawing body right edge
    bom_frac = crop_regions.get("bom_region", (0.50, 0.00, 1.00, 0.25))
    # Drawing body: from left edge to just before title block right column
    # Use 0.96 as safe right edge (leaves room for revision block)
    drawing_body_frac = (0.00, 0.03, 0.96, min(tb_y_top + 0.02, 0.82))
    drawing_body_px   = crop_fraction_to_px(drawing_body_frac, img_w, img_h)

    # Both dimensions and GD&T use the full drawing body
    hints["dimensions"] = drawing_body_px
    hints["gdt"]        = drawing_body_px

    print(f"    [region_hints] drawing_body={drawing_body_frac} "
          f"→ px={drawing_body_px}")
    return hints


# ─────────────────────────────────────────────────────────────────────────────
# NVIDIA API  (unchanged from v3)
# ─────────────────────────────────────────────────────────────────────────────

def call_nvidia_vision(image_b64: str, user_prompt: str,
                       retries: int = 3) -> str:
    import urllib.request
    import urllib.error

    if not NVIDIA_API_KEY:
        raise EnvironmentError(
            "NVIDIA_API_KEY not set.\n"
            "Windows : set NVIDIA_API_KEY=nvapi-...\n"
            "Linux   : export NVIDIA_API_KEY=nvapi-..."
        )

    payload = {
        "model": VISION_MODEL_ID,
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
    }
    data = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(
        f"{NVIDIA_BASE_URL}/chat/completions",
        data=data,
        headers={
            "Content-Type":  "application/json",
            "Authorization": f"Bearer {NVIDIA_API_KEY}",
        },
        method="POST",
    )
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            print(f"    [API] HTTP {e.code} attempt {attempt}/{retries}: {body[:300]}")
        except Exception as e:
            print(f"    [API] Attempt {attempt}/{retries} failed: {e}")
        if attempt < retries:
            wait = 4 * attempt
            print(f"    [API] Retrying in {wait}s...")
            time.sleep(wait)
        else:
            raise RuntimeError(f"All {retries} API attempts failed.")


def parse_json_response(raw: str) -> Any:
    text = raw.strip()
    if "```" in text:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if m:
            text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for sc, ec in [("{", "}"), ("[", "]")]:
        s = text.find(sc)
        e = text.rfind(ec)
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(text[s:e+1])
            except json.JSONDecodeError:
                pass
    return {"error": "parse_failed", "raw_response": raw}


# ─────────────────────────────────────────────────────────────────────────────
# PROMPTS  (all unchanged from v3)
# ─────────────────────────────────────────────────────────────────────────────

PROMPT_TITLE_BLOCK_CONTROLLED = """Extract ALL title block information from this engineering drawing.

LOCATION: The title block is in the BOTTOM-RIGHT corner of this drawing.
DO NOT read the parts list or BOM table which may appear in the upper portion.
Focus ONLY on the bordered block containing PART NUMBER, SCALE, DRAWN BY,
CHECKED BY, APPROVED BY, WEIGHT, SHEET, DESCRIPTION fields.

CRITICAL FIELD RULES — read these carefully:
- part_number: copy the value next to "PART NUMBER:" in the title block only.
- tolerance_standard: copy the EXACT text printed.
- weight: copy the EXACT printed value including any brackets e.g. [.2].
- drawn_date / checked_date / approved_date: read each digit individually.
  Do not guess the year. If the year is unclear, return null.
- drawn_by / checked_by / approved_by: copy only the 2-3 character initials.
- units: look for "ALL DIMNS ARE IN MM" or a UNITS field. Copy exactly.

RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT.

{
  "title_block": {
    "part_number": null,
    "drawing_number": null,
    "description": null,
    "revision": null,
    "material": null,
    "material_standard": null,
    "units": null,
    "scale": null,
    "sheet_number": null,
    "sheet_size": null,
    "weight": null,
    "volume": null,
    "drawn_by": null,
    "drawn_date": null,
    "checked_by": null,
    "checked_date": null,
    "approved_by": null,
    "approved_date": null,
    "release_status": null,
    "company_name": null,
    "tolerance_standard": null
  }
}"""

PROMPT_TITLE_BLOCK_BASIC = """Extract the title block from the BOTTOM-RIGHT corner of this engineering drawing.
Do NOT read the parts list or BOM table.
Return JSON with key "title_block" containing all visible fields.
Use null for absent fields. Never use empty string.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""

PROMPT_DIMENSIONS_CONTROLLED = """Extract ALL visible dimensions from this engineering drawing. Be thorough — there may be 15 or more.

IMPORTANT RULES:
- Extract EVERY dimension value: lengths, widths, heights, diameters (Ø), radii (R), angles (°), thread callouts.
- ALWAYS include dimensions with TYP suffix (e.g. "R3 TYP", "90° TYP", "R1.6 TYP") — copy the full text including "TYP".
- ALWAYS include radius dimensions like R3, R5, R1.6 — do not skip them.
- DO NOT include part names, part numbers, or BOM descriptions as dimensions.
- DO NOT include GD&T tolerance values (values inside control frame boxes) as dimensions.
- For unit: if "ALL DIMNS ARE IN MM", set unit to "MM" for all.
- If a value is unclear, set status to "uncertain".
- Copy raw_text exactly as it appears in the drawing (e.g. "R3 TYP" not just "R3").
- Do NOT stop before you have found every dimension in the image.

COMMON TYPES TO LOOK FOR:
  Linear: plain numbers like 75, 106, 16.5, 20
  Diameter: Ø6.2
  Radius: R3, R5, R1.6 (often with TYP suffix)
  Angle: 90°, 120°, 150° (often with TYP suffix)
  Tolerance: 84.7+0.2 (bilateral/unilateral)
  Thickness: 1.6 THK

RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT.

{
  "dimensions": [
    {
      "raw_text": null,
      "value": null,
      "tolerance": null,
      "unit": null,
      "type": "linear | diameter | radius | angle | thread | null",
      "status": "clear | uncertain"
    }
  ]
}"""

PROMPT_DIMENSIONS_BASIC = """Extract 5 to 10 dimensions from this engineering drawing.
Only actual dimension values. Do NOT include part descriptions or GD&T callouts.
For each: raw_text, value, tolerance, unit, type, status (clear/uncertain).
Return JSON with a "dimensions" array.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""

PROMPT_GDT_CONTROLLED = """Extract ALL GD&T feature control frames, PMI annotations, weld symbols,
and surface finish callouts visible in this engineering drawing.

GD&T FEATURE CONTROL FRAME — a rectangular box containing:
  [GEOMETRIC SYMBOL | TOLERANCE | DATUM(S)]
  Example: ⊕ | Ø0.2 | A | B | C  means "Position: 0.2mm diameter zone, datums A, B, C"

GD&T SYMBOL REFERENCE — identify each symbol precisely:
  ⊕ = position (TARGET SHAPE: circle with cross-hairs inside box)
  ⊥ = perpendicularity (target shape: T rotated 90°)
  ∥ = parallelism  (double horizontal lines)
  — = flatness (single horizontal line)
  ○ = circularity / roundness
  ⌭ = cylindricity
  ↗ = angularity
  ⌒ = profile of a surface
  ⌀ = diameter symbol (prefix to numeric tolerance)

DATUM SEPARATOR: The dividers "|" inside a feature control frame separate the symbol,
tolerance, and datum letters. They are NOT parallel (∥) symbols.
So "|⊕|Ø0.2|A|B|C|" means position, 0.2, datums A B C. NOT "∥" as symbol.

CRITICAL RULES:
1. Extract EVERY feature control frame box visible, including those with ⊕ (position).
2. For tolerance, include the full value including Ø prefix: e.g. "Ø0.2" not "0.2".
3. Datums: list each datum letter separately: ["A","B","C"] not "A B C".
4. DO NOT confuse dimension values with GD&T tolerances.
5. DO NOT include plain dimension values (lengths, angles) in the gdt array.
6. If surface finish symbols (Ra value) are present, include them.

RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT.

{
  "gdt": [
    {
      "raw_text": null,
      "symbol": "position | perpendicularity | flatness | parallelism | circularity | cylindricity | angularity | profile | null",
      "tolerance": null,
      "datums": [],
      "modifier": "MMC | LMC | RFS | null",
      "status": "clear | partial | uncertain"
    }
  ],
  "weld_symbols": [],
  "surface_finish": []
}"""

PROMPT_GDT_BASIC = """Extract all GD&T callouts, weld symbols, and surface finish symbols.
Do NOT include plain dimension numbers.
For each: raw_text, symbol name, tolerance, datums, modifier, status.
Return JSON with "gdt", "weld_symbols", "surface_finish" arrays.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""

PROMPT_BOM_CONTROLLED = """Extract the Bill of Materials (parts list / BOM) table from this engineering drawing.
Copy values exactly. If a cell is blank, return null. NEVER return empty string "".
If there is no BOM table, return {"bom": []}.

RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT.

{
  "bom": [
    {"sl_no": null, "part_number": null, "description": null,
     "qty": null, "material": null, "remarks": null}
  ]
}"""

PROMPT_BOM_BASIC = """Extract the Bill of Materials table from this engineering drawing.
For each row: sl_no, part_number, description, qty, material, remarks.
Use null (not empty string) for blank cells. Return {"bom": []} if no table.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""

PROMPT_NOTES_CONTROLLED = """Extract ONLY the notes and general annotations from this engineering drawing.

SCOPE: Only text labelled NOTE: or NOTE 1:, NOTE 2:, or numbered as 1. 2. 3.
DO NOT include part names, dimensions, weld callout text, or title block text.

If no qualifying notes, return {"notes": []}.

RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT.

{
  "notes": [
    {
      "number": null,
      "text": null,
      "type": "general | inspection | process | tolerance | other"
    }
  ]
}"""

PROMPT_NOTES_BASIC = """Extract only the numbered or labelled notes from this engineering drawing.
Include only NOTE: labelled or numbered standalone notes.
For each: number, text (exact copy), type.
Return JSON with "notes" array. Return {"notes": []} if none.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""


# ─────────────────────────────────────────────────────────────────────────────
# HALLUCINATION DETECTION  (unchanged from v3)
# ─────────────────────────────────────────────────────────────────────────────

def detect_and_reject_hallucinations(parsed: dict, raw_pdf_text: str) -> dict:
    import copy
    pdf_upper = raw_pdf_text.upper()
    flagged   = []
    checked   = 0
    cleaned   = copy.deepcopy(parsed)

    def check_and_null(obj: dict, key: str, field_path: str):
        nonlocal checked
        value = obj.get(key)
        if value is None or value == "":
            return
        val_clean = str(value).strip().upper()
        if len(val_clean) < 2:
            return
        checked += 1
        if val_clean not in pdf_upper:
            words = val_clean.split()
            found_words = sum(1 for w in words if w in pdf_upper)
            threshold = 0.6 if len(words) > 3 else 1.0
            if found_words < len(words) * threshold:
                flagged.append({
                    "field": field_path, "original_value": value,
                    "reason": (
                        f"{found_words}/{len(words)} words found in PDF text"
                        if len(words) > 1 else "value not found in PDF text"
                    ),
                })
                obj[key] = None
                obj[f"{key}_flagged"]   = True
                obj[f"{key}_original"]  = value

    tb = cleaned.get("title_block", {})
    if isinstance(tb, dict):
        for k in ["part_number", "drawing_number", "revision", "scale",
                  "sheet_number", "drawn_by", "checked_by", "approved_by",
                  "release_status", "description", "weight",
                  "tolerance_standard", "drawn_date", "checked_date", "approved_date"]:
            check_and_null(tb, k, f"title_block.{k}")
    for i, row in enumerate(cleaned.get("bom", [])):
        if isinstance(row, dict):
            check_and_null(row, "part_number", f"bom[{i}].part_number")
            check_and_null(row, "description",  f"bom[{i}].description")
    for i, dim in enumerate(cleaned.get("dimensions", [])):
        if isinstance(dim, dict):
            check_and_null(dim, "raw_text", f"dimensions[{i}].raw_text")

    if checked == 0:           risk = "unknown"
    elif len(flagged) == 0:    risk = "low"
    elif len(flagged)/checked < 0.2: risk = "moderate"
    else:                      risk = "high"

    return {
        "cleaned_parsed":     cleaned,
        "hallucination_risk": risk,
        "flagged_values":     flagged,
        "checked_count":      checked,
        "flagged_count":      len(flagged),
    }


# ─────────────────────────────────────────────────────────────────────────────
# POST-PROCESSING  (unchanged from v3)
# ─────────────────────────────────────────────────────────────────────────────

def postprocess_dimensions(parsed: dict, default_unit: str = None) -> dict:
    import copy
    result = copy.deepcopy(parsed)
    dims   = result.get("dimensions", [])
    if not isinstance(dims, list):
        return result
    cleaned = []
    for dim in dims:
        if not isinstance(dim, dict):
            continue
        raw = dim.get("raw_text") or ""
        val = dim.get("value")
        if val is None and re.search(r"[A-Za-z]", raw):
            print(f"    [postprocess] Removed non-dimension entry: {raw!r}")
            continue
        if dim.get("unit") is None and default_unit:
            dim["unit"] = default_unit
            dim["unit_source"] = "injected_from_drawing_header"
        cleaned.append(dim)
    result["dimensions"] = cleaned
    return result


def postprocess_gdt(parsed: dict) -> dict:
    import copy
    result = copy.deepcopy(parsed)
    gdt    = result.get("gdt", [])
    if not isinstance(gdt, list):
        return result
    cleaned = []
    for entry in gdt:
        if not isinstance(entry, dict):
            continue
        symbol = (entry.get("symbol") or "").lower()
        datums = entry.get("datums", [])
        if symbol in ("dimension", "") and not datums:
            raw = entry.get("raw_text") or ""
            if not re.search(r"[⊥∥—○⊕↗⌒⌭⌀]", raw):
                print(f"    [postprocess] Removed dimension from GD&T: {raw!r}")
                continue
        if (symbol in ("", "none") or symbol is None):
            raw = entry.get("raw_text") or ""
            if re.match(r"^\d+\.?\d*$", raw.strip()):
                print(f"    [postprocess] Removed plain number from GD&T: {raw!r}")
                continue
        cleaned.append(entry)
    result["gdt"] = cleaned
    return result


# ─────────────────────────────────────────────────────────────────────────────
# TASK RUNNER  (same as v3, but returns parsed for grounding)
# ─────────────────────────────────────────────────────────────────────────────

def run_task(task_name: str, image_b64: str,
             prompt_controlled: str, prompt_basic: str,
             stability_runs: int = 1,
             postprocess_fn=None,
             pdf_text: str = "") -> dict:
    print(f"      -> Controlled prompt")
    raw_c    = call_nvidia_vision(image_b64, prompt_controlled)
    parsed_c = parse_json_response(raw_c)

    if postprocess_fn and "error" not in parsed_c:
        parsed_c = postprocess_fn(parsed_c)

    hall_c = {}
    if pdf_text and "error" not in parsed_c:
        hall_c   = detect_and_reject_hallucinations(parsed_c, pdf_text)
        parsed_c = hall_c.pop("cleaned_parsed", parsed_c)

    return {
        "task": task_name,
        "controlled_prompt": {
            "raw_response": raw_c, "parsed": parsed_c,
            "json_valid": "error" not in parsed_c, "hallucination_check": hall_c,
        },
    }


def _dim_key(d: dict) -> tuple[Any, ...] | None:
    if not isinstance(d, dict):
        return None
    raw = (d.get("raw_text") or "").strip().lower()
    val = str(d.get("value") if d.get("value") is not None else "")
    tol = str(d.get("tolerance") if d.get("tolerance") is not None else "")
    if not raw and not val:
        return None
    return (raw, val, tol)


def _gdt_key(e: dict) -> tuple[Any, ...] | None:
    if not isinstance(e, dict):
        return None
    raw = (e.get("raw_text") or "").strip().lower()
    sym = (e.get("symbol") or "").lower()
    dats = tuple(e.get("datums") or []) if isinstance(e.get("datums"), list) else ()
    if not raw and not sym and not dats:
        return None
    return (raw, sym, dats)


def _merge_dimensions_parsed(
    primary_parsed: dict,
    extra_parsed: list[dict],
    yolo_views: list[dict],
) -> dict:
    """Union dimension rows from full-page + per-YOLO-view VLM runs; dedupe by key."""
    if not extra_parsed:
        return primary_parsed

    if isinstance(primary_parsed, dict) and "error" in primary_parsed:
        for i, ep in enumerate(extra_parsed):
            if isinstance(ep, dict) and "error" not in ep:
                out = copy.deepcopy(ep)
                for d in out.get("dimensions") or []:
                    if isinstance(d, dict):
                        d["source"] = "yolo_view_only"
                        d["view_index"] = i
                return out
        return primary_parsed

    out = copy.deepcopy(primary_parsed)
    dims = out.get("dimensions")
    if not isinstance(dims, list):
        dims = []
    seen: set[tuple[Any, ...]] = set()
    for d in dims:
        k = _dim_key(d)
        if k:
            seen.add(k)
    for i, ep in enumerate(extra_parsed):
        if not isinstance(ep, dict) or "error" in ep:
            continue
        vm = yolo_views[i] if i < len(yolo_views) else {}
        for d in ep.get("dimensions") or []:
            if not isinstance(d, dict):
                continue
            k = _dim_key(d)
            if k is None or k in seen:
                continue
            seen.add(k)
            d2 = copy.deepcopy(d)
            d2["source"] = "yolo_view"
            d2["view_index"] = i
            if vm.get("class_name"):
                d2["yolo_class"] = vm["class_name"]
            dims.append(d2)
    out["dimensions"] = dims
    return out


def _merge_gdt_parsed(
    primary_parsed: dict,
    extra_parsed: list[dict],
    yolo_views: list[dict],
) -> dict:
    if not extra_parsed:
        return primary_parsed

    if isinstance(primary_parsed, dict) and "error" in primary_parsed:
        for i, ep in enumerate(extra_parsed):
            if isinstance(ep, dict) and "error" not in ep:
                out = copy.deepcopy(ep)
                for e in out.get("gdt") or []:
                    if isinstance(e, dict):
                        e["source"] = "yolo_view_only"
                        e["view_index"] = i
                return out
        return primary_parsed

    out = copy.deepcopy(primary_parsed)
    glist = out.get("gdt")
    if not isinstance(glist, list):
        glist = []
    seen: set[tuple[Any, ...]] = set()
    for e in glist:
        k = _gdt_key(e)
        if k:
            seen.add(k)
    for i, ep in enumerate(extra_parsed):
        if not isinstance(ep, dict) or "error" in ep:
            continue
        vm = yolo_views[i] if i < len(yolo_views) else {}
        for e in ep.get("gdt") or []:
            if not isinstance(e, dict):
                continue
            k = _gdt_key(e)
            if k is None or k in seen:
                continue
            seen.add(k)
            e2 = copy.deepcopy(e)
            e2["source"] = "yolo_view"
            e2["view_index"] = i
            if vm.get("class_name"):
                e2["yolo_class"] = vm["class_name"]
            glist.append(e2)
    out["gdt"] = glist
    return out


def _yolo_view_bboxes_px(yolo_views: list[dict]) -> list[tuple]:
    out: list[tuple] = []
    for v in yolo_views or []:
        b = v.get("bbox_px")
        if b and len(b) == 4:
            out.append(tuple(int(x) for x in b))
    return out


def _union_bbox_px(boxes: list[tuple]) -> tuple | None:
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def run_dimensions_yolo_crops_only(
    page_img: Image.Image,
    yolo_views: list[dict],
    default_unit: str | None,
    stability_runs: int,
    pdf_text: str,
    out_dir=None,
) -> tuple[dict, None]:
    """YOLO flow: dimension VLM calls only on each YOLO view crop (no full-page pass).
    Saves each crop as PNG to out_dir/crops/ for inspection.
    """
    dim_pp = lambda p: postprocess_dimensions(p, default_unit)
    crop_dir = Path(out_dir) / "crops" if out_dir is not None else None
    if not yolo_views:
        full_b64 = image_to_base64(page_img)
        return (
            run_task(
                "dimensions", full_b64,
                PROMPT_DIMENSIONS_CONTROLLED, PROMPT_DIMENSIONS_BASIC,
                stability_runs=stability_runs,
                postprocess_fn=dim_pp, pdf_text=pdf_text,
            ),
            None,
        )

    extras: list[dict] = []
    last_raw = ""
    for i, v in enumerate(yolo_views):
        x0, y0, x1, y1 = v["bbox_px"]
        crop = page_img.crop((x0, y0, x1, y1))
        save_crop_png(crop, crop_dir, f"dims_view{i+1}_{x0}_{y0}_{x1}_{y1}.png")
        b64 = image_to_base64(crop)
        print(f"      -> YOLO flow dimension crop {i + 1}/{len(yolo_views)} ({x0},{y0})-({x1},{y1})")
        r = run_task(
            "dimensions", b64,
            PROMPT_DIMENSIONS_CONTROLLED, PROMPT_DIMENSIONS_BASIC,
            stability_runs=stability_runs,
            postprocess_fn=dim_pp, pdf_text=pdf_text,
        )
        extras.append(r["controlled_prompt"]["parsed"])
        last_raw = r["controlled_prompt"].get("raw_response") or last_raw

    merged = _merge_dimensions_parsed({"dimensions": []}, extras, yolo_views)
    hall: dict = {}
    if pdf_text and isinstance(merged, dict) and "error" not in merged:
        hall = detect_and_reject_hallucinations(merged, pdf_text)
        merged = hall.pop("cleaned_parsed", merged)

    out = {
        "task": "dimensions",
        "controlled_prompt": {
            "raw_response": last_raw or "[yolo_flow: merged view crops]",
            "parsed": merged,
            "json_valid": isinstance(merged, dict) and "error" not in merged,
            "hallucination_check": hall,
        },
        "yolo_view_merge": {
            "task": "dimensions",
            "mode": "yolo_crops_only",
            "n_views": len(yolo_views),
            "per_view_runs": len(extras),
        },
    }
    return out, None


def run_gdt_yolo_crops_only(
    page_img: Image.Image,
    yolo_views: list[dict],
    stability_runs: int,
    pdf_text: str,
    out_dir=None,
) -> tuple[dict, None]:
    """YOLO flow: GD&T VLM calls only on each YOLO view crop (no full-page pass).

    Improvements vs v3:
    - Uses MAX_GDT_IMAGE_PX (1568px) to preserve small GD&T symbols when resizing.
    - Saves each crop as PNG to out_dir/crops/ for debugging.
    - Full-page fallback: if all YOLO crops return 0 GD&T items, re-runs on the
      full page image so symbols near crop boundaries are not missed.
    """
    crop_dir = Path(out_dir) / "crops" if out_dir is not None else None
    if not yolo_views:
        full_b64 = image_to_base64(page_img, MAX_GDT_IMAGE_PX)
        return (
            run_task(
                "gdt", full_b64,
                PROMPT_GDT_CONTROLLED, PROMPT_GDT_BASIC,
                stability_runs=stability_runs,
                postprocess_fn=postprocess_gdt, pdf_text=pdf_text,
            ),
            None,
        )

    extras: list[dict] = []
    last_raw = ""
    for i, v in enumerate(yolo_views):
        x0, y0, x1, y1 = v["bbox_px"]
        crop = page_img.crop((x0, y0, x1, y1))
        save_crop_png(crop, crop_dir, f"gdt_view{i+1}_{x0}_{y0}_{x1}_{y1}.png")
        # Use higher resolution so small GD&T symbols (⊕ ⊥ ∥) are not blurred
        b64 = image_to_base64(crop, MAX_GDT_IMAGE_PX)
        print(f"      -> YOLO flow GD&T crop {i + 1}/{len(yolo_views)} ({x0},{y0})-({x1},{y1})")
        r = run_task(
            "gdt", b64,
            PROMPT_GDT_CONTROLLED, PROMPT_GDT_BASIC,
            stability_runs=stability_runs,
            postprocess_fn=postprocess_gdt, pdf_text=pdf_text,
        )
        extras.append(r["controlled_prompt"]["parsed"])
        last_raw = r["controlled_prompt"].get("raw_response") or last_raw

    merged = _merge_gdt_parsed({"gdt": []}, extras, yolo_views)
    hall: dict = {}
    if pdf_text and isinstance(merged, dict) and "error" not in merged:
        hall = detect_and_reject_hallucinations(merged, pdf_text)
        merged = hall.pop("cleaned_parsed", merged)

    # ── Fallback: YOLO crops returned 0 GD&T items → run full-page extraction ──
    merged_gdt_list = merged.get("gdt", []) if isinstance(merged, dict) else []
    if not merged_gdt_list:
        print(f"    [gdt_fallback] YOLO crops → 0 GD&T items. Running full-page fallback...")
        save_crop_png(page_img, crop_dir, "gdt_fallback_fullpage.png")
        full_b64 = image_to_base64(page_img, MAX_GDT_IMAGE_PX)
        fb = run_task(
            "gdt", full_b64,
            PROMPT_GDT_CONTROLLED, PROMPT_GDT_BASIC,
            stability_runs=stability_runs,
            postprocess_fn=postprocess_gdt, pdf_text=pdf_text,
        )
        merged   = fb["controlled_prompt"]["parsed"]
        hall     = fb["controlled_prompt"].get("hallucination_check", {})
        last_raw = fb["controlled_prompt"].get("raw_response") or last_raw
        print(f"    [gdt_fallback] Full-page result: "
              f"{len(merged.get('gdt', [])) if isinstance(merged, dict) else 0} GD&T item(s) found")

    out = {
        "task": "gdt",
        "controlled_prompt": {
            "raw_response": last_raw or "[yolo_flow: merged view crops]",
            "parsed": merged,
            "json_valid": isinstance(merged, dict) and "error" not in merged,
            "hallucination_check": hall,
        },
        "yolo_view_merge": {
            "task": "gdt",
            "mode": "yolo_crops_only",
            "n_views": len(yolo_views),
            "per_view_runs": len(extras),
        },
    }
    return out, None


def run_dimensions_with_yolo_views(
    page_img: Image.Image,
    full_b64: str,
    yolo_views: list[dict],
    default_unit: str | None,
    stability_runs: int,
    pdf_text: str,
) -> tuple[dict, dict]:
    dim_pp = lambda p: postprocess_dimensions(p, default_unit)
    primary = run_task(
        "dimensions", full_b64,
        PROMPT_DIMENSIONS_CONTROLLED, PROMPT_DIMENSIONS_BASIC,
        stability_runs=stability_runs,
        postprocess_fn=dim_pp, pdf_text=pdf_text,
    )
    baseline_only = copy.deepcopy(primary)
    if not yolo_views:
        return primary, baseline_only

    extras: list[dict] = []
    for i, v in enumerate(yolo_views):
        x0, y0, x1, y1 = v["bbox_px"]
        crop = page_img.crop((x0, y0, x1, y1))
        b64 = image_to_base64(crop)
        print(f"      -> YOLO view {i + 1}/{len(yolo_views)} dimensions ({x0},{y0})-({x1},{y1})")
        r = run_task(
            "dimensions", b64,
            PROMPT_DIMENSIONS_CONTROLLED, PROMPT_DIMENSIONS_BASIC,
            stability_runs=stability_runs,
            postprocess_fn=dim_pp, pdf_text=pdf_text,
        )
        extras.append(r["controlled_prompt"]["parsed"])

    merged = _merge_dimensions_parsed(
        primary["controlled_prompt"]["parsed"], extras, yolo_views
    )
    out = copy.deepcopy(primary)
    hall: dict = {}
    if pdf_text and isinstance(merged, dict) and "error" not in merged:
        hall = detect_and_reject_hallucinations(merged, pdf_text)
        merged = hall.pop("cleaned_parsed", merged)
    out["controlled_prompt"]["parsed"] = merged
    out["controlled_prompt"]["json_valid"] = (
        isinstance(merged, dict) and "error" not in merged
    )
    out["controlled_prompt"]["hallucination_check"] = hall
    out["yolo_view_merge"] = {
        "task": "dimensions",
        "n_views": len(yolo_views),
        "per_view_runs": len(extras),
    }
    return out, baseline_only


def run_gdt_with_yolo_views(
    page_img: Image.Image,
    full_b64: str,
    yolo_views: list[dict],
    stability_runs: int,
    pdf_text: str,
) -> tuple[dict, dict]:
    primary = run_task(
        "gdt", full_b64,
        PROMPT_GDT_CONTROLLED, PROMPT_GDT_BASIC,
        stability_runs=stability_runs,
        postprocess_fn=postprocess_gdt, pdf_text=pdf_text,
    )
    baseline_only = copy.deepcopy(primary)
    if not yolo_views:
        return primary, baseline_only

    extras: list[dict] = []
    for i, v in enumerate(yolo_views):
        x0, y0, x1, y1 = v["bbox_px"]
        crop = page_img.crop((x0, y0, x1, y1))
        b64 = image_to_base64(crop)
        print(f"      -> YOLO view {i + 1}/{len(yolo_views)} GD&T ({x0},{y0})-({x1},{y1})")
        r = run_task(
            "gdt", b64,
            PROMPT_GDT_CONTROLLED, PROMPT_GDT_BASIC,
            stability_runs=stability_runs,
            postprocess_fn=postprocess_gdt, pdf_text=pdf_text,
        )
        extras.append(r["controlled_prompt"]["parsed"])

    merged = _merge_gdt_parsed(
        primary["controlled_prompt"]["parsed"], extras, yolo_views
    )
    out = copy.deepcopy(primary)
    hall = {}
    if pdf_text and isinstance(merged, dict) and "error" not in merged:
        hall = detect_and_reject_hallucinations(merged, pdf_text)
        merged = hall.pop("cleaned_parsed", merged)
    out["controlled_prompt"]["parsed"] = merged
    out["controlled_prompt"]["json_valid"] = (
        isinstance(merged, dict) and "error" not in merged
    )
    out["controlled_prompt"]["hallucination_check"] = hall
    out["yolo_view_merge"] = {
        "task": "gdt",
        "n_views": len(yolo_views),
        "per_view_runs": len(extras),
    }
    return out, baseline_only


def run_title_block_task(page_img: Image.Image, crop_regions: dict,
                         dpi: int, stability_runs: int,
                         pdf_text: str, out_dir=None) -> dict:
    print(f"      -> Primary: crop (title block region)")
    crop_dir = Path(out_dir) / "crops" if out_dir is not None else None
    coords   = crop_regions.get("title_block", (0.60, 0.78, 1.00, 1.00))
    cropped  = crop_image(page_img, coords)
    save_crop_png(cropped, crop_dir, "title_block_crop.png")
    crop_b64 = image_to_base64(cropped)

    raw_crop    = call_nvidia_vision(crop_b64, PROMPT_TITLE_BLOCK_CONTROLLED)
    parsed_crop = parse_json_response(raw_crop)
    hall_crop   = {}
    if pdf_text and "error" not in parsed_crop:
        hall_crop   = detect_and_reject_hallucinations(parsed_crop, pdf_text)
        parsed_crop = hall_crop.pop("cleaned_parsed", parsed_crop)

    return {
        "task": "title_block", "primary_mode": "crop",
        "crop_result": {
            "mode": "Crop", "raw_response": raw_crop,
            "parsed": parsed_crop, "json_valid": "error" not in parsed_crop,
            "hallucination_check": hall_crop,
        },
        # Expose crop as "controlled_prompt" for compatibility with grounding helpers
        "controlled_prompt": {
            "raw_response": raw_crop, "parsed": parsed_crop,
            "json_valid": "error" not in parsed_crop, "hallucination_check": hall_crop,
        },
    }


def run_full_page_vs_crop(page_img: Image.Image, dpi: int,
                          crop_regions: dict, pdf_text: str) -> dict:
    results  = {}
    full_b64 = image_to_base64(page_img)
    print(f"    [Mode A] Full page at {dpi} DPI")
    for task_label, prompt in [
        ("title_block", PROMPT_TITLE_BLOCK_CONTROLLED),
        ("dimensions",  PROMPT_DIMENSIONS_CONTROLLED),
        ("gdt",         PROMPT_GDT_CONTROLLED),
    ]:
        print(f"      Task: {task_label}")
        raw    = call_nvidia_vision(full_b64, prompt)
        parsed = parse_json_response(raw)
        results[f"full_page_{task_label}"] = {
            "mode": "Full Page", "dpi": dpi, "task": task_label,
            "parsed": parsed, "raw_response": raw,
            "json_valid": "error" not in parsed,
        }
    region_task_map = {
        "title_block":       ("title_block", PROMPT_TITLE_BLOCK_CONTROLLED),
        "dimension_cluster": ("dimensions",  PROMPT_DIMENSIONS_CONTROLLED),
        "gdt_region":        ("gdt",         PROMPT_GDT_CONTROLLED),
        "bom_region":        ("bom",         PROMPT_BOM_CONTROLLED),
    }
    for region_name, coords in crop_regions.items():
        task_label, prompt = region_task_map.get(
            region_name, ("unknown", PROMPT_TITLE_BLOCK_CONTROLLED))
        print(f"    [Mode B] Crop '{region_name}' -> {task_label}")
        cropped  = crop_image(page_img, coords)
        crop_b64 = image_to_base64(cropped)
        raw      = call_nvidia_vision(crop_b64, prompt)
        parsed   = parse_json_response(raw)
        results[f"crop_{region_name}"] = {
            "mode": "Crop", "region": region_name, "dpi": dpi,
            "task": task_label, "parsed": parsed,
            "raw_response": raw, "json_valid": "error" not in parsed,
        }
    return results


def evaluate_output_reliability(task_results: list, pdf_text: str) -> dict:
    total = valid_json_count = null_used_count = 0
    hall_details = []
    for result in task_results:
        entry = result.get("controlled_prompt", {})
        if not entry:
            continue
        total += 1
        parsed = entry.get("parsed", {})
        if entry.get("json_valid"):
            valid_json_count += 1
        if "null" in json.dumps(parsed):
            null_used_count += 1
        hc = entry.get("hallucination_check", {})
        if hc:
            hall_details.append(hc)
    risks = [h.get("hallucination_risk", "unknown") for h in hall_details]
    overall_hall = (
        "unknown"  if not risks else
        "low"      if all(r == "low"  for r in risks) else
        "high"     if any(r == "high" for r in risks) else
        "moderate"
    )
    json_rate = valid_json_count / total if total else 0
    return {
        "total_calls":            total,
        "valid_json_count":       valid_json_count,
        "valid_json_rate":        f"{valid_json_count}/{total}",
        "null_used_count":        null_used_count,
        "json_reliability_score": (
            "Good" if json_rate == 1.0 else "Moderate" if json_rate >= 0.7 else "Weak"
        ),
        "hallucination_risk":     overall_hall,
        "hallucination_details":  hall_details,
    }


# ─────────────────────────────────────────────────────────────────────────────
# GROUNDING HELPER  — attach grounding result to an existing task dict
# ─────────────────────────────────────────────────────────────────────────────

def attach_grounding(task_dict: dict, grounded_task: GroundedTask) -> dict:
    """
    Add the grounding result as a top-level "grounding" key in the task dict.
    Non-destructive — original VLM output is untouched.
    """
    task_dict["grounding"] = grounded_task.to_dict()
    return task_dict


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PAGE PIPELINE  — updated v4 flow
# ─────────────────────────────────────────────────────────────────────────────

def _grounding_summary_dict(grounded_tasks: dict) -> dict:
    return {
        cat: {
            "grounded":   gt.grounded_count,
            "total":      gt.total_count,
            "rate":       gt.to_dict()["grounded_rate"],
        }
        for cat, gt in grounded_tasks.items()
    }


def _run_annotation_pass(
    page_img: Image.Image,
    grounded_tasks: dict,
    annotation_dir: str,
) -> tuple[dict, list, int]:
    try:
        annot_results = run_direct_annotation(
            page_img=page_img,
            grounded_tasks=grounded_tasks,
            output_folder=annotation_dir,
            show_labels=True,
        )
        annotation_images = [
            {"name": "All Detections", "section": "all",
             "path": annot_results.get("combined_image", "")},
        ] + [
            {"name": cat, "section": cat,
             "path": info.get("image_path", "")}
            for cat, info in annot_results.get("per_category", {}).items()
        ]
        total_annot = int(annot_results.get("total_detections", 0) or 0)
        return annot_results, annotation_images, total_annot
    except Exception as e:
        print(f"    [annotate] Warning — {annotation_dir}: {e}")
        return {}, [], 0


def process_page(
    pdf_path: str,
    page_index: int,
    dpi: int,
    crop_regions: dict,
    stability_runs: int,
    out_dir: Path,
    progress_callback=None,
    yolo_flow: bool = False,
) -> dict:
    """
    Full extraction + grounding + annotation pipeline for one PDF page.

    v4.1 flow — fully dynamic, no hardcoded regions:
      Stage 0A: Build coordinate evidence layer (EvidenceStore) from PDF words
      Stage 0B: Detect drawing layout regions dynamically (RegionDetector)
      Stage 0C: YOLO view detection — only when yolo_flow=True (after raster render)
      Stage 1:  Run 7 VLM extraction tasks
      Stage 1B: Score and select best source per task (ExtractionSelector)
      Stage 1C: Cross-task decontamination (remove GD&T↔dim crossovers)
      Stage 2:  Ground each task against the evidence layer + detected regions
      Stage 3:  Direct annotation from stored bboxes

    yolo_flow: If True, run YOLO on the rendered page, restrict evidence + grounding
      hints for dimensions/GD&T to the union of YOLO view boxes, and run Tasks 2–3
      VLM only on each view crop (merged). If YOLO finds no views, falls back to
      full-sheet behaviour for those tasks. Normal flow (yolo_flow=False) never loads YOLO.
    """
    print(f"\n  -- Page {page_index} at {dpi} DPI --")

    # ── STAGE 0A: Build coordinate evidence layer ──────────────────────────
    print(f"\n  [Stage 0A] Building coordinate evidence layer...")
    evidence_store = build_evidence_store(pdf_path, page_index, dpi)

    # ── STAGE 0B: Dynamic region detection ────────────────────────────────
    print(f"\n  [Stage 0B] Detecting drawing layout regions...")
    region_detector = RegionDetector(pdf_path, page_index, dpi)
    detected_regions = region_detector.detect()
    region_hints     = region_detector.region_hints_for_grounding()

    # Save detected regions to meta
    has_bom_table = detected_regions.get("has_bom", False)
    print(f"    [regions] has_bom={has_bom_table}")

    # ── Render page image & extract plain text ─────────────────────────────
    page_img     = pdf_page_to_image(pdf_path, page_index=page_index, dpi=dpi)
    img_w, img_h = page_img.size
    full_b64     = image_to_base64(page_img)
    full_b64_gdt = image_to_base64(page_img, MAX_GDT_IMAGE_PX)  # Higher res for GD&T symbols
    pdf_text     = extract_plain_text(pdf_path, page_index=page_index)
    default_unit = extract_default_unit(pdf_text)
    if default_unit:
        print(f"    [unit] Drawing unit detected: {default_unit}")

    # ── Stage 0C: YOLO view boxes (only when yolo_flow) ───────────────────
    yolo_views: list = []
    yolo_preview_fp = out_dir / "yolo_detection_preview.png"
    yolo_weights_str: str | None = None
    if yolo_flow:
        from modules.view_detector_yolo import (
            PREVIEW_FILENAME,
            default_yolo_weights,
            detect_drawing_views,
        )

        print(f"\n  [Stage 0C] YOLO view detection (yolo_flow)...")
        yolo_preview_fp = out_dir / PREVIEW_FILENAME
        yolo_weights_str = str(default_yolo_weights())
        yolo_views = detect_drawing_views(
            page_img, detected_regions, preview_path=yolo_preview_fp
        )
    else:
        print(f"\n  [Stage 0C] YOLO — skipped (normal flow)")

    if yolo_flow and yolo_views:
        yolo_boxes = _yolo_view_bboxes_px(yolo_views)
        evidence_store = filter_evidence_store_to_regions(evidence_store, yolo_boxes)
        union_hint = _union_bbox_px(yolo_boxes)
        if union_hint:
            region_hints["dimensions"] = union_hint
            region_hints["gdt"] = union_hint
            print(f"    [yolo_flow] Dimensions/GD&T grounding hints → YOLO union bbox {union_hint} "
                  f"(not layout drawing_body)")
    elif yolo_flow and not yolo_views:
        print(f"    [yolo_flow] No YOLO views kept — using full evidence + layout hints for dims/GD&T")

    extraction_flow = (
        "yolo_views" if (yolo_flow and yolo_views)
        else "yolo_fallback" if yolo_flow
        else "normal"
    )

    meta = {
        "page_index":        page_index,
        "dpi":               dpi,
        "image_size":        [img_w, img_h],
        "default_unit":      default_unit,
        "pdf_path":          str(pdf_path),
        "model":             VISION_MODEL_ID,
        "evidence_items":    len(evidence_store),
        "detected_regions":  detected_regions,
        "has_bom_table":     has_bom_table,
        "extraction_flow":   extraction_flow,
        "yolo_flow":         yolo_flow,
        "yolo_views":        yolo_views,
        "yolo_weights":      yolo_weights_str,
        "yolo_detection_preview": (
            yolo_preview_fp.name if yolo_flow and yolo_preview_fp.is_file() else None
        ),
    }

    if yolo_flow and (yolo_views or yolo_preview_fp.is_file()):
        save_task_json(
            out_dir,
            "yolo_views.json",
            {
                "views": yolo_views,
                "model_weights": yolo_weights_str or "",
                "detection_preview_png": yolo_preview_fp.name if yolo_preview_fp.is_file() else None,
            },
        )

    # ── Create a single GroundingEngine for all tasks this page ──────────
    grounder = GroundingEngine(evidence_store)

    # ── STAGE 1: VLM extraction tasks ─────────────────────────────────────

    # Task 1 — Title Block
    print(f"\n  [Task 1] Title Block")
    t1 = run_title_block_task(page_img, crop_regions, dpi, stability_runs, pdf_text, out_dir=out_dir)
    t1["meta"] = meta

    # Task 2 — Dimensions
    print(f"\n  [Task 2] Dimensions")
    t2_baseline_raw: dict | None = None
    t3_baseline_raw: dict | None = None
    if yolo_flow and yolo_views:
        print(f"    [yolo_flow] Dimension extraction on {len(yolo_views)} YOLO view crop(s) only")
        t2, t2_baseline_raw = run_dimensions_yolo_crops_only(
            page_img, yolo_views, default_unit, stability_runs, pdf_text, out_dir=out_dir
        )
    else:
        dim_pp = lambda p: postprocess_dimensions(p, default_unit)
        t2 = run_task("dimensions", full_b64,
                      PROMPT_DIMENSIONS_CONTROLLED, PROMPT_DIMENSIONS_BASIC,
                      stability_runs=stability_runs,
                      postprocess_fn=dim_pp, pdf_text=pdf_text)
    t2["meta"] = meta

    # Task 3 — GD&T / PMI
    print(f"\n  [Task 3] GD&T / PMI")
    if yolo_flow and yolo_views:
        print(f"    [yolo_flow] GD&T extraction on {len(yolo_views)} YOLO view crop(s) only")
        t3, t3_baseline_raw = run_gdt_yolo_crops_only(
            page_img, yolo_views, stability_runs, pdf_text, out_dir=out_dir
        )
    else:
        # Normal flow: use higher resolution image for GD&T so small symbols are clear
        t3 = run_task("gdt", full_b64_gdt,
                      PROMPT_GDT_CONTROLLED, PROMPT_GDT_BASIC,
                      stability_runs=stability_runs,
                      postprocess_fn=postprocess_gdt, pdf_text=pdf_text)
    t3["meta"] = meta

    # Task 4 — Full page vs crop comparison
    print(f"\n  [Task 4] Full Page vs Cropped Regions (skipped)")
    t4_out = {"meta": meta, "skipped": True, "skipped_reason": "basic_prompt_disabled"}
    save_task_json(out_dir, "task4_fullpage_vs_crop.json", t4_out)
    if progress_callback:
        progress_callback({"task_file": "task4_fullpage_vs_crop.json",
                           "task_key": "full_vs_crop", "data": t4_out})

    # Task 5 — Reliability (run before grounding so it uses raw VLM outputs)
    print(f"\n  [Task 5] Output Reliability")
    t5 = evaluate_output_reliability([t1, t2, t3], pdf_text)
    t5["meta"] = meta
    save_task_json(out_dir, "task5_reliability.json", t5)
    if progress_callback:
        progress_callback({"task_file": "task5_reliability.json",
                           "task_key": "output_reliability", "data": t5})

    # Task 6 — BOM (skip VLM call entirely if no BOM table detected)
    print(f"\n  [Task 6] BOM / Parts List")
    if has_bom_table:
        t6 = run_task("bom", full_b64,
                      PROMPT_BOM_CONTROLLED, PROMPT_BOM_BASIC,
                      stability_runs=stability_runs, pdf_text=pdf_text)
    else:
        print(f"    [bom] No BOM table detected on this page — skipping VLM call")
        t6 = {
            "task": "bom",
            "controlled_prompt": {
                "raw_response": "",
                "parsed": {"bom": []},
                "json_valid": True,
                "hallucination_check": {},
            },
            "skipped_reason": "no_bom_table_detected",
        }
    t6["meta"] = meta

    # Task 7 — Notes
    print(f"\n  [Task 7] Drawing Notes")
    t7 = run_task("notes", full_b64,
                  PROMPT_NOTES_CONTROLLED, PROMPT_NOTES_BASIC,
                  stability_runs=stability_runs, pdf_text=pdf_text)
    t7["meta"] = meta

    # ── STAGE 1B: Score and select best source per task ───────────────────
    print(f"\n  [Stage 1B] Selecting best extraction source per task...")
    all_task_results = {
        "task1_title_block": t1,
        "task2_dimensions":  t2,
        "task3_gdt":         t3,
        "task6_bom":         t6,
        "task7_notes":       t7,
    }
    selector = ExtractionSelector(all_task_results)

    # ── STAGE 1C: Cross-task decontamination ──────────────────────────────
    print(f"\n  [Stage 1C] Cross-task decontamination...")
    clean_parsed = selector.decontaminate()
    # Save decontaminated parsed back into task dicts for grounding
    # (injected as "decontaminated_parsed" so original is preserved)
    t1["decontaminated_parsed"] = clean_parsed.get("title_block", {})
    t2["decontaminated_parsed"] = clean_parsed.get("dimensions", {})
    t3["decontaminated_parsed"] = clean_parsed.get("gdt", {})
    t6["decontaminated_parsed"] = clean_parsed.get("bom", {})
    t7["decontaminated_parsed"] = clean_parsed.get("notes", {})

    # ── STAGE 2: Grounding — use decontaminated parsed ────────────────────
    print(f"\n  [Stage 2] Grounding extracted fields...")

    # Helper: get decontaminated parsed or fall back to best_parsed
    def _get_clean(task_dict, category):
        dp = task_dict.get("decontaminated_parsed", {})
        if dp and "error" not in dp:
            return dp
        return selector.best_parsed(category)

    gt1 = grounder.ground_task("title_block", _get_clean(t1, "title_block"),
                                region_hints.get("title_block"))
    attach_grounding(t1, gt1)
    save_task_json(out_dir, "task1_title_block.json", t1)
    if progress_callback:
        progress_callback({"task_file": "task1_title_block.json",
                           "task_key": "title_block", "data": t1})

    # Use YOLO-view-aware grounding for dims/GDT when we have per-view extractions.
    # This constrains each dimension to its source view's bbox, eliminating the
    # cross-view collision bug (e.g. '75' in view1 and '75' in view3 getting
    # merged into a single wrong-position box).
    if yolo_flow and yolo_views:
        yolo_boxes = _yolo_view_bboxes_px(yolo_views)
        union_hint = region_hints.get("dimensions")  # fallback = union box
        gt2 = grounder.ground_task_yolo_views(
            "dimensions", _get_clean(t2, "dimensions"),
            yolo_boxes, fallback_region_hint_px=union_hint,
        )
        gt3 = grounder.ground_task_yolo_views(
            "gdt", _get_clean(t3, "gdt"),
            yolo_boxes, fallback_region_hint_px=region_hints.get("gdt"),
        )
    else:
        gt2 = grounder.ground_task("dimensions", _get_clean(t2, "dimensions"),
                                    region_hints.get("dimensions"))
        gt3 = grounder.ground_task("gdt", _get_clean(t3, "gdt"),
                                    region_hints.get("gdt"))
    attach_grounding(t2, gt2)
    save_task_json(out_dir, "task2_dimensions.json", t2)
    if progress_callback:
        progress_callback({"task_file": "task2_dimensions.json",
                           "task_key": "dimensions", "data": t2})

    attach_grounding(t3, gt3)
    save_task_json(out_dir, "task3_gdt.json", t3)
    if progress_callback:
        progress_callback({"task_file": "task3_gdt.json",
                           "task_key": "gdt_pmi", "data": t3})

    gt6 = grounder.ground_task("bom", _get_clean(t6, "bom"),
                                region_hints.get("bom"))
    attach_grounding(t6, gt6)
    save_task_json(out_dir, "task6_bom.json", t6)
    if progress_callback:
        progress_callback({"task_file": "task6_bom.json",
                           "task_key": "bom", "data": t6})

    gt7 = grounder.ground_task("notes", _get_clean(t7, "notes"),
                                region_hints.get("notes"))
    attach_grounding(t7, gt7)
    save_task_json(out_dir, "task7_notes.json", t7)
    if progress_callback:
        progress_callback({"task_file": "task7_notes.json",
                           "task_key": "notes", "data": t7})

    # ── STAGE 2a: Resolve Cross-Task Collisions ────────────────────────────────
    print(f"\n  [Stage 2a] Resolving cross-task collisions...")
    from grounding_engine import resolve_cross_task_collisions
    grounded_main = {
        "title_block": gt1, "dimensions": gt2, "gdt": gt3,
        "bom": gt6, "notes": gt7
    }
    n_cross = resolve_cross_task_collisions(grounded_main)
    print(f"    [grounding] {n_cross} cross-task collisions suppressed")
    # Re-save tasks with updated collision info
    save_task_json(out_dir, "task1_title_block.json", t1)
    save_task_json(out_dir, "task2_dimensions.json", t2)
    save_task_json(out_dir, "task3_gdt.json", t3)
    save_task_json(out_dir, "task6_bom.json", t6)
    save_task_json(out_dir, "task7_notes.json", t7)


    # ── STAGE 2b: Baseline grounding (full-page dims/GD&T only, when YOLO ran) ─
    gt2_bl = None
    gt3_bl = None
    if yolo_views and t2_baseline_raw and t3_baseline_raw:
        print(f"\n  [Stage 2b] Baseline grounding (full-page VLM only — for UI comparison)...")
        t2_bl = copy.deepcopy(t2_baseline_raw)
        t3_bl = copy.deepcopy(t3_baseline_raw)
        t2_bl["meta"] = meta
        t3_bl["meta"] = meta
        baseline_bundle = {
            "task1_title_block": t1,
            "task2_dimensions":  t2_bl,
            "task3_gdt":         t3_bl,
            "task6_bom":         t6,
            "task7_notes":       t7,
        }
        sel_b = ExtractionSelector(baseline_bundle)
        clean_b = sel_b.decontaminate()
        t2_bl["decontaminated_parsed"] = clean_b.get("dimensions", {})
        t3_bl["decontaminated_parsed"] = clean_b.get("gdt", {})

        def _get_clean_b(task_dict: dict, category: str):
            dp = task_dict.get("decontaminated_parsed", {})
            if dp and "error" not in dp:
                return dp
            return sel_b.best_parsed(category)

        gt2_bl = grounder.ground_task(
            "dimensions", _get_clean_b(t2_bl, "dimensions"),
            region_hints.get("dimensions"),
        )
        gt3_bl = grounder.ground_task(
            "gdt", _get_clean_b(t3_bl, "gdt"),
            region_hints.get("gdt"),
        )
        
        grounded_bl = {
            "title_block": gt1, "dimensions": gt2_bl, "gdt": gt3_bl,
            "bom": gt6, "notes": gt7
        }
        n_cross_bl = resolve_cross_task_collisions(grounded_bl)
        print(f"    [grounding] Baseline: {n_cross_bl} cross-task collisions suppressed")

        attach_grounding(t2_bl, gt2_bl)
        attach_grounding(t3_bl, gt3_bl)
        save_task_json(out_dir, "task2_dimensions_baseline.json", t2_bl)
        save_task_json(out_dir, "task3_gdt_baseline.json", t3_bl)

    # ── STAGE 3: Direct annotation from stored bboxes ──────────────────────
    print(f"\n  [Stage 3] Direct Annotation (from grounded bboxes)...")
    annot_results_baseline: dict = {}
    annotation_images_baseline: list = []
    total_annot_baseline = 0

    if yolo_views and gt2_bl is not None and gt3_bl is not None:
        dir_baseline = str(out_dir / "annotations_baseline")
        print(f"    [annotate] Flow A — full-page VLM only → {dir_baseline}")
        grounded_baseline = {
            "title_block": gt1,
            "dimensions":  gt2_bl,
            "gdt":         gt3_bl,
            "bom":         gt6,
            "notes":       gt7,
        }
        annot_results_baseline, annotation_images_baseline, total_annot_baseline = (
            _run_annotation_pass(page_img, grounded_baseline, dir_baseline)
        )
        gs_baseline = _grounding_summary_dict(grounded_baseline)
        if progress_callback:
            progress_callback({
                "task_file": "annotations_baseline.json",
                "task_key":  "_annotations_baseline",
                "data": {
                    "annotation_images":  annotation_images_baseline,
                    "annotation_results": annot_results_baseline,
                    "grounding_summary":  gs_baseline,
                    "page_index":         page_index,
                    "dpi":                dpi,
                    "flow_label":         "full_page_vlm_only",
                },
            })

    annotation_dir_yolo = str(out_dir / "annotations")
    grounded_yolo = {
        "title_block": gt1,
        "dimensions":  gt2,
        "gdt":         gt3,
        "bom":         gt6,
        "notes":       gt7,
    }
    if yolo_flow and yolo_views:
        flow_note = "YOLO flow — view-crop VLM + filtered evidence / union hints"
    elif yolo_flow:
        flow_note = "YOLO flow — no views; full-sheet fallback for dims/GD&T"
    else:
        flow_note = "Normal flow — full-sheet VLM"
    print(f"    [annotate] {flow_note} → {annotation_dir_yolo}")
    annot_results, annotation_images, total_annot = _run_annotation_pass(
        page_img, grounded_yolo, annotation_dir_yolo
    )
    grounding_summary = _grounding_summary_dict(grounded_yolo)

    if progress_callback:
        progress_callback({
            "task_file": "annotations.json",
            "task_key":  "_annotations",
            "data": {
                "annotation_images":  annotation_images,
                "annotation_results": annot_results,
                "grounding_summary":  grounding_summary,
                "page_index":         page_index,
                "dpi":                dpi,
                "flow_label":         extraction_flow,
            },
        })

    all_tasks = {
        "task1_title_block":      t1,
        "task2_dimensions":       t2,
        "task3_gdt":              t3,
        "task4_fullpage_vs_crop": t4_out,
        "task5_reliability":      t5,
        "task6_bom":              t6,
        "task7_notes":            t7,
    }

    return {
        "page_index":          page_index,
        "dpi":                 dpi,
        "out_dir":             str(out_dir),
        "annotation_images":   annotation_images,
        "annotation_results":  annot_results,
        "grounding_summary":   grounding_summary,
        "total_grounded":      total_annot,
        "annotation_images_baseline": annotation_images_baseline,
        "annotation_results_baseline": annot_results_baseline,
        "total_grounded_baseline":     total_annot_baseline,
        "tasks":               all_tasks,
    }


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY  (updated with grounding stats)
# ─────────────────────────────────────────────────────────────────────────────

def build_summary(drawing_id: str, all_results: list, out_base: Path) -> dict:
    def score(task_data: dict) -> str:
        if not task_data:
            return "Not tested"
        vc = task_data.get("controlled_prompt", {}).get("json_valid", False)
        vb = task_data.get("basic_prompt",      {}).get("json_valid", False)
        if vc and vb: return "Good"
        if vc or vb:  return "Moderate"
        return "Weak"

    matrix = {}
    for run in all_results:
        dpi   = run.get("dpi", "?")
        tasks = run.get("tasks", {})
        t5    = tasks.get("task5_reliability", {})
        hall  = t5.get("hallucination_risk", "unknown")
        gs    = run.get("grounding_summary", {})

        # Total grounded fields across all categories
        total_grounded = sum(v.get("grounded", 0) for v in gs.values())
        total_fields   = sum(v.get("total", 0)    for v in gs.values())

        matrix[f"dpi_{dpi}"] = {
            "model":                   VISION_MODEL_ID,
            "dpi":                     dpi,
            "title_block_extraction":  score(tasks.get("task1_title_block")),
            "dimension_extraction":    score(tasks.get("task2_dimensions")),
            "gdt_parsing":             score(tasks.get("task3_gdt")),
            "bom_extraction":          score(tasks.get("task6_bom")),
            "notes_extraction":        score(tasks.get("task7_notes")),
            "json_reliability":        t5.get("json_reliability_score", "Not tested"),
            "hallucination_control": (
                "Good"     if hall == "low"     else
                "Moderate" if hall == "moderate" else
                "Weak"     if hall == "high"     else
                "Not tested"
            ),
            "grounded_fields":         f"{total_grounded}/{total_fields}",
            "grounding_by_category": {
                cat: v.get("rate", "0/0") for cat, v in gs.items()
            },
            "annotation_engine":       "direct_v2",
            "output_folder":           str(out_base / f"dpi_{dpi}"),
        }

    summary = {
        "model":       VISION_MODEL_ID,
        "drawing_id":  drawing_id,
        "pipeline":    "v4_evidence_grounded",
        "dpi_runs":    len(all_results),
        "output_base": str(out_base),
        "file_map": {
            f"dpi_{run['dpi']}": {
                t: str(out_base / f"dpi_{run['dpi']}" / f"{t}.json")
                for t in [
                    "task1_title_block", "task2_dimensions", "task3_gdt",
                    "task4_fullpage_vs_crop", "task5_reliability",
                    "task6_bom", "task7_notes",
                ]
            }
            for run in all_results
        },
        "model_comparison_matrix": matrix,
        "pipeline_stages": [
            "Stage 0: Build coordinate evidence layer (PDF words + pixel bboxes)",
            "Stage 1: VLM extraction — 7 tasks unchanged from v3",
            "Stage 2: Immediate grounding after each task (value → bbox_px stored in task JSON)",
            "Stage 3: Direct annotation — draw from stored bboxes (no re-search)",
        ],
    }

    save_task_json(out_base, "summary.json", summary)
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Engineering Drawing Extractor v4 — Evidence-Grounded Pipeline"
    )
    parser.add_argument("--pdf",         required=True)
    parser.add_argument("--drawing-id",  default=None)
    parser.add_argument("--dpi",         type=int, default=None)
    parser.add_argument("--page",        type=int, default=None)
    parser.add_argument("--runs",        type=int, default=1)
    parser.add_argument("--crop-preset", default=DEFAULT_CROP_PRESET,
                        choices=list(CROP_PRESETS.keys()))
    parser.add_argument("--yolo", action="store_true", help="Enable YOLO view extraction flow")

    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        print(f"ERROR: PDF not found: {args.pdf}")
        sys.exit(1)

    drawing_id   = args.drawing_id or Path(args.pdf).stem
    crop_regions = CROP_PRESETS[args.crop_preset]
    dpi_list     = [args.dpi] if args.dpi else DEFAULT_DPI_LIST
    total_pages  = get_page_count(args.pdf)

    if args.page is not None:
        if args.page >= total_pages:
            print(f"ERROR: --page {args.page} out of range (PDF has {total_pages} page(s))")
            sys.exit(1)
        pages = [args.page]
    else:
        pages = list(range(total_pages))

    out_paths = make_output_dirs(drawing_id, dpi_list)

    print(f"\n{'='*60}")
    print(f"  Engineering Drawing Extractor  v4  (Evidence-Grounded)")
    print(f"  Model       : {VISION_MODEL_ID}")
    print(f"  PDF         : {args.pdf}")
    print(f"  Drawing ID  : {drawing_id}")
    print(f"  Total pages : {total_pages}  |  Processing: {pages}")
    print(f"  DPI runs    : {dpi_list}")
    print(f"  Crop preset : {args.crop_preset}")
    print(f"  Stability   : {args.runs} run(s) per task")
    print(f"  Output dir  : {out_paths['base'].resolve()}")
    print(f"{'='*60}")

    all_results = []

    for dpi in dpi_list:
        print(f"\n{'─'*60}")
        print(f"  DPI = {dpi}")
        print(f"{'─'*60}")
        dpi_dir = out_paths[f"dpi_{dpi}"]

        for pg in pages:
            result = process_page(
                pdf_path       = args.pdf,
                page_index     = pg,
                dpi            = dpi,
                crop_regions   = crop_regions,
                stability_runs = args.runs,
                out_dir        = dpi_dir,
                yolo_flow      = args.yolo,
            )
            result["drawing_id"] = drawing_id
            result["dpi"]        = dpi
            all_results.append(result)

        print(f"\n  Building combined JSON for DPI {dpi}...")
        combine_dpi_task_jsons(dpi_dir, dpi, drawing_id)

    print(f"\n\nBuilding summary...")
    summary = build_summary(drawing_id, all_results, out_paths["base"])

    print(f"\n  Building final combined JSON...")
    combine_all_dpis(out_paths["base"], dpi_list, drawing_id)

    print(f"\n{'='*60}")
    print(f"  Done.  Results: {out_paths['base'].resolve()}")
    print(f"\n  Folder layout:")
    for dpi in dpi_list:
        print(f"    dpi_{dpi}/")
        for t in ["task1_title_block", "task2_dimensions", "task3_gdt",
                  "task4_fullpage_vs_crop", "task5_reliability",
                  "task6_bom", "task7_notes"]:
            print(f"      {t}.json          ← VLM output + grounding.fields[].bbox_px")
        print(f"      dpi_{dpi}_all.json")
        print(f"      annotations/")
        print(f"        annotated_all.png           ← all categories combined")
        print(f"        annotated_all_clean.png     ← no labels")
        print(f"        annotated_title_block.png")
        print(f"        annotated_dimensions.png")
        print(f"        annotated_gdt.png")
        print(f"        annotated_bom.png")
        print(f"        annotated_notes.png")
        print(f"        detection_manifest.json")
    print(f"    summary.json")
    print(f"    combined_all.json")

    print(f"\n  Grounding matrix:")
    hdr = f"  {'DPI':<7} {'Title':<12} {'Dims':<12} {'GD&T':<12} {'BOM':<12} {'Notes':<12}"
    print(hdr)
    print(f"  {'─'*64}")
    for key, row in summary["model_comparison_matrix"].items():
        gc = row.get("grounding_by_category", {})
        print(f"  {str(row['dpi']):<7} "
              f"{gc.get('title_block','?'):<12} "
              f"{gc.get('dimensions','?'):<12} "
              f"{gc.get('gdt','?'):<12} "
              f"{gc.get('bom','?'):<12} "
              f"{gc.get('notes','?'):<12}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()