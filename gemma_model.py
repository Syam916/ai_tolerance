"""
Engineering Drawing Extractor — Gemma 3 27B Vision (Google / NVIDIA NIM)  v3
=============================================================================

FUNCTION REUSE AUDIT (LLaMA v3 → Gemma 3):
  COPIED EXACTLY (22 functions — model-agnostic):
    pdf_page_to_image, get_page_count, image_to_base64, crop_image,
    extract_plain_text, extract_default_unit, make_output_dirs, save_task_json,
    parse_json_response, all 7 prompt strings (PROMPT_*), CROP_PRESETS,
    detect_and_reject_hallucinations, postprocess_dimensions, postprocess_gdt,
    test_output_stability, run_task, run_title_block_task,
    run_full_page_vs_crop, evaluate_output_reliability, process_page

  ADAPTED FOR GEMMA (4 sections):
    1. CONFIG          — VISION_MODEL_ID = "google/gemma-3-27b-it"
                         MAX_IMAGE_PX = 896 (SigLIP native, not 1120)
    2. SYSTEM_MESSAGE  — Same JSON-only instruction + Gemma verbosity note
    3. call_nvidia_vision() — Model ID change; Gemma-specific temperature note;
                              top_k/top_p/min_p exposed as optional params
    4. build_summary() — Model name in output; Gemma-specific risk notes
    5. main()          — Description text; default output prefix

ALL v3 IMPROVEMENTS PRESENT (same as LLaMA v3):
  1.  Title block prompt — location anchor (bottom-right, ignore BOM)
  2.  Title block prompt — anti-hallucination field instructions
  3.  Title block — crop is primary extraction mode
  4.  Hallucination rejection — flagged values nulled + marked
  5.  GD&T prompt — symbol reference table (⊥ ∥ — ○ ⊕ etc.)
  6.  GD&T prompt — explicit plain-dimension exclusion rule
  7.  GD&T post-processing — removes plain numbers from gdt array
  8.  Dimensions — unit injected from drawing header where null
  9.  Dimensions — non-dimension entries filtered (part names etc.)
  10. All prompts — system/user message split
  11. All prompts — hard JSON-only reminder at end of every user message
  12. BOM — null not empty string
  13. Notes — scope boundary (only NOTE: or numbered items)
  14. Output — per-task JSON files, one folder per DPI

OUTPUT FOLDER STRUCTURE:
  <drawing_id>_gemma3_results/
    dpi_300/
      task1_title_block.json       ← saved immediately after task completes
      task2_dimensions.json
      task3_gdt.json
      task4_fullpage_vs_crop.json
      task5_reliability.json
      task6_bom.json
      task7_notes.json
    dpi_600/
      task1_title_block.json
      ... (same 7 files)
    summary.json

GEMMA 3 vs LLaMA KEY DIFFERENCES:
  - Model ID:      google/gemma-3-27b-it  (vs meta/llama-3.2-90b-vision-instruct)
  - MAX_IMAGE_PX:  896px  (SigLIP encoder native — avoids pan-and-scan tile split)
  - Temperature:   0.0 for extraction (Gemma recommends 1.0 for general use;
                   0.0 is better for deterministic JSON output)
  - API endpoint:  Same NVIDIA NIM — same API key works for both models

Usage:
    python gemma3_drawing_extractor.py --pdf drawing.pdf
    python gemma3_drawing_extractor.py --pdf drawing.pdf --dpi 300
    python gemma3_drawing_extractor.py --pdf drawing.pdf --runs 3
    python gemma3_drawing_extractor.py --pdf drawing.pdf --crop-preset bottom_right
    python gemma3_drawing_extractor.py --pdf drawing.pdf --page 1

Requirements:
    pip install pymupdf pillow

NVIDIA API key (same key works for LLaMA and Gemma):
    Windows : set  NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxx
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

import fitz          # PyMuPDF
from PIL import Image
import io


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  ← GEMMA-SPECIFIC (differs from LLaMA v3)
# ─────────────────────────────────────────────────────────────────────────────

NVIDIA_API_KEY  = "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"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"   # same endpoint as LLaMA

# DIFFERENCE 1: model ID
VISION_MODEL_ID = "google/gemma-3-27b-it"

DEFAULT_DPI_LIST = [300, 600]

# DIFFERENCE 2: image size cap
# Gemma 3 uses SigLIP vision encoder with native resolution 896×896px.
# Sending larger images triggers the "pan and scan" tile algorithm, which
# can split engineering drawing annotations across tile boundaries, losing
# context for feature control frames and fine tolerances.
# Keeping to 896px gives the encoder a single clean tile of the full image.
MAX_IMAGE_PX = 896   # LLaMA uses 1120

MAX_TOKENS = 4096    # Gemma 3 27B NIM cap is 8192; 4096 is safe and sufficient

# DIFFERENCE 3: System message
# Same JSON-only enforcement as LLaMA, with an extra note about verbosity.
# Gemma 3 tends to be more verbose than LLaMA even with temperature=0;
# the added instruction suppresses preambles and postambles.
SYSTEM_MESSAGE = (
    "You are a precision engineering drawing parser. "
    "You ONLY respond with valid JSON — no markdown, no bullet points, "
    "no explanations, no text before or after the JSON object. "
    "Do not add any preamble like 'Here is the JSON' or any postamble. "
    "If a field is not visible or cannot be read, return null for that field. "
    "Never guess or infer values not explicitly visible in the drawing. "
    "Never return empty strings — use null for absent values."
)

# ── Crop presets (identical to LLaMA v3) ─────────────────────────────────────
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
# OUTPUT FOLDER HELPERS  (identical to LLaMA v3)
# ─────────────────────────────────────────────────────────────────────────────

def make_output_dirs(drawing_id: str, dpi_list: list, output_root: Path | None = None) -> dict:
    """
    Create output folder structure and return path map.
    Uses '_gemma3_results' suffix to distinguish from LLaMA runs.

    Structure:
      [output_root/]<drawing_id>_gemma3_results/
        dpi_300/
        dpi_600/
    """
    root = output_root if output_root is not None else Path.cwd()
    base = root / f"{drawing_id}_gemma3_results"
    base.mkdir(parents=True, exist_ok=True)
    paths = {"base": base}
    for dpi in dpi_list:
        dpi_dir = base / f"dpi_{dpi}"
        dpi_dir.mkdir(exist_ok=True)
        paths[f"dpi_{dpi}"] = dpi_dir
    print(f"\n  Output folder: {base.resolve()}")
    return paths


def save_task_json(out_dir: Path, filename: str, data: dict):
    """Save one task result as JSON immediately after the task completes."""
    filepath = out_dir / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"    [saved] {filepath}")


# ─────────────────────────────────────────────────────────────────────────────
# PDF → IMAGE HELPERS  (identical to LLaMA v3)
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
    """
    Cap longest edge at max_px.
    Gemma 3 specific: 896px keeps within SigLIP native resolution.
    Beyond 896px Gemma uses pan-and-scan tiling which fragments
    engineering annotations across tile edges.
    """
    w, h = img.size
    longest = max(w, h)
    if longest <= max_px:
        return img
    scale = max_px / longest
    new_w, new_h = int(w * scale), int(h * scale)
    print(f"    [resize] {w}x{h} -> {new_w}x{new_h} (Gemma SigLIP cap: {max_px}px)")
    return img.resize((new_w, new_h), Image.LANCZOS)


def image_to_base64(img: Image.Image) -> str:
    """Lossless PNG base64 — no JPEG blur on tolerances or GD&T symbols."""
    img = resize_if_needed(img)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def crop_image(img: Image.Image, region: tuple) -> Image.Image:
    w, h   = img.size
    left   = int(region[0] * w)
    top    = int(region[1] * h)
    right  = int(region[2] * w)
    bottom = int(region[3] * h)
    return img.crop((left, top, right, bottom))


def extract_plain_text(pdf_path: str, page_index: int = 0) -> str:
    doc  = fitz.open(pdf_path)
    page = doc[page_index]
    text = page.get_text("text")
    doc.close()
    return text


def extract_default_unit(pdf_text: str) -> str:
    """
    Detect unit system from raw PDF text.
    Returns 'MM', 'INCH', or None.
    Used to inject unit into dimension entries where unit is null.
    """
    upper = pdf_text.upper()
    if "ALL DIMNS ARE IN MM" in upper or "DIMENSIONS IN MM" in upper or "UNITS: MM" in upper:
        return "MM"
    if "ALL DIMNS ARE IN INCH" in upper or "DIMENSIONS IN INCH" in upper or "UNITS: INCH" in upper:
        return "INCH"
    m = re.search(r"UNITS\s*[:\-]\s*(MM|INCH|IN\b|MILLIMETER)", upper)
    if m:
        u = m.group(1)
        return "MM" if u in ("MM", "MILLIMETER") else "INCH"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# NVIDIA API CALL  ← GEMMA-SPECIFIC
# ─────────────────────────────────────────────────────────────────────────────

def call_nvidia_vision(image_b64: str, user_prompt: str,
                       retries: int = 3) -> str:
    """
    Send image + prompt to Gemma 3 27B on NVIDIA NIM.

    GEMMA vs LLaMA DIFFERENCES:
    - model: "google/gemma-3-27b-it"  (not meta/llama-3.2-90b-vision-instruct)
    - MAX_IMAGE_PX: 896  (not 1120)
    - temperature: Using 0.0 for deterministic extraction. Gemma team
      recommends temperature=1.0 for general use, but 0.0 gives more
      consistent JSON for extraction tasks. If you see looping or
      degraded output, try temperature=0.2.
    - Optional Gemma sampling params (commented out below):
        top_k=64, top_p=0.95, min_p=0.0
      These are the Gemma-recommended defaults for general tasks.
      For structured extraction, leave them out (temperature=0 overrides).

    API format: Same OpenAI-compatible /chat/completions endpoint as LLaMA.
    System/user message split is used (same as LLaMA v3) for reliable JSON output.
    """
    import urllib.request
    import urllib.error

    if not NVIDIA_API_KEY:
        raise EnvironmentError(
            "NVIDIA_API_KEY not set.\n"
            "Windows : set  NVIDIA_API_KEY=nvapi-...\n"
            "Linux   : export NVIDIA_API_KEY=nvapi-..."
        )

    payload = {
        "model": VISION_MODEL_ID,   # ← google/gemma-3-27b-it
        "messages": [
            # System/user split — same approach as LLaMA v3
            # Gemma respects the system role on NIM
            {
                "role": "system",
                "content": SYSTEM_MESSAGE
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_b64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": user_prompt
                    }
                ]
            }
        ],
        "max_tokens":  MAX_TOKENS,
        "temperature": 0.0,
        # Gemma optional params — uncomment if temperature=0 gives degraded output:
        # "top_k":  64,
        # "top_p":  0.95,
        # "min_p":  0.0,
    }

    data = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(
        f"{NVIDIA_BASE_URL}/chat/completions",
        data=data,
        headers={
            "Content-Type":  "application/json",
            "Authorization": f"Bearer {NVIDIA_API_KEY}",
        },
        method="POST"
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
    """Identical to LLaMA v3 — robust JSON extraction from model output."""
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
# PROMPTS  (identical to LLaMA v3 — all improvements apply to Gemma equally)
# ─────────────────────────────────────────────────────────────────────────────

# ── Task 1: Title Block ───────────────────────────────────────────────────────

PROMPT_TITLE_BLOCK_CONTROLLED = """Extract ALL title block information from this engineering drawing.

LOCATION: The title block is in the BOTTOM-RIGHT corner of this drawing.
DO NOT read the parts list or BOM table which may appear in the upper portion.
Focus ONLY on the bordered block containing PART NUMBER, SCALE, DRAWN BY,
CHECKED BY, APPROVED BY, WEIGHT, SHEET, DESCRIPTION fields.

CRITICAL FIELD RULES — read these carefully:
- part_number: copy the value next to "PART NUMBER:" in the title block only.
- tolerance_standard: copy the EXACT text printed. Do NOT substitute known
  standard names like ISO 2768 or ASME Y14.5. If it says "REFER TO STANDARD"
  copy that exactly.
- weight: copy the EXACT printed value including any brackets e.g. [.2].
  Do not round or reformat it.
- drawn_date / checked_date / approved_date: read each digit individually.
  Do not guess the year. If the year is unclear, return null.
- drawn_by / checked_by / approved_by: copy only the 2-3 character initials
  printed next to each label. Do not invent initials.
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
Return JSON with key "title_block" containing all visible fields:
part_number, drawing_number, description, revision, material, material_standard,
units, scale, sheet_number, sheet_size, weight, volume, drawn_by, drawn_date,
checked_by, checked_date, approved_by, approved_date, release_status,
company_name, tolerance_standard.
Use null for absent fields. Never use empty string. Copy text exactly as printed.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""


# ── Task 2: Dimensions ────────────────────────────────────────────────────────

PROMPT_DIMENSIONS_CONTROLLED = """Extract ALL visible dimensions from this engineering drawing. Aim for 5-10.

IMPORTANT RULES:
- Extract only dimension values: lengths, widths, heights, diameters, radii, angles, threads.
- DO NOT include part names, part numbers, or BOM descriptions as dimensions.
  Example of what NOT to include: M5X0.8mm_HEX_WELDNUT_DIN929
- DO NOT include GD&T tolerance values (e.g. 0.4 A) as dimensions — those belong in GD&T.
- For unit: if the drawing header says "ALL DIMNS ARE IN MM", set unit to "MM" for all.
- If a value is unclear, set status to "uncertain". Never guess a value.
- Copy raw_text exactly as it appears in the drawing.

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
Only include actual dimension values (lengths, widths, heights, diameters, radii, angles, threads).
Do NOT include part descriptions, part names, or GD&T tolerance callouts.
For each dimension: raw_text (exactly as printed), value, tolerance, unit, type, status (clear/uncertain).
Return as JSON with a "dimensions" array.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""


# ── Task 3: GD&T / PMI ───────────────────────────────────────────────────────

PROMPT_GDT_CONTROLLED = """Extract ALL GD&T callouts, PMI annotations, weld symbols, and surface finish
callouts visible in this engineering drawing.

GD&T SYMBOL REFERENCE — use these names when you identify the symbol:
  ⊥ = perpendicularity    ∥ = parallelism         — = flatness
  ○ = circularity          ⌭ = cylindricity         ⊕ = position
  ↗ = angularity           ⌒ = profile of surface   ⌀ = diameter symbol

FEATURE CONTROL FRAME: a rectangular box containing a symbol + tolerance + datum
letters (e.g. ⊥ | 0.4 | A) — extract symbol, tolerance value, and datum letters separately.

IMPORTANT EXCLUSIONS:
- DO NOT include plain dimension values (lengths, widths, heights) in the gdt array.
  These are NOT GD&T callouts.
- Only include callouts that contain a GD&T symbol, a weld symbol, a surface finish
  symbol, or a datum reference frame.
- If surface finish is not visible, return an empty surface_finish array — do NOT invent Ra values.

Copy raw_text exactly as observed. If a symbol cannot be identified, return null for symbol field.
If parsing is partial, set status to "partial".

RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT.

{
  "gdt": [
    {
      "raw_text": null,
      "symbol": null,
      "tolerance": null,
      "datums": [],
      "modifier": null,
      "status": "clear | partial | uncertain"
    }
  ],
  "weld_symbols": [],
  "surface_finish": []
}"""

PROMPT_GDT_BASIC = """Extract all GD&T callouts, weld symbols, and surface finish symbols from this engineering drawing.
Do NOT include plain dimension numbers — only items with a GD&T geometric symbol, weld annotation, or surface finish mark.
Common GD&T symbols: perpendicularity (⊥), flatness (—), position (⊕), parallelism (∥), circularity (○).
For each: raw_text, symbol name, tolerance, datums (list), modifier (MMC/LMC/RFS), status (clear/partial/uncertain).
Return JSON with "gdt", "weld_symbols", "surface_finish" arrays.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""


# ── Task 6: BOM ──────────────────────────────────────────────────────────────

PROMPT_BOM_CONTROLLED = """Extract the Bill of Materials (parts list / BOM) table from this engineering drawing.

RULES:
- Copy values exactly as printed in the BOM table.
- If a cell is blank, return null. NEVER return an empty string "".
- If there is no BOM table visible return {"bom": []}.

RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT.

{
  "bom": [
    {
      "sl_no": null,
      "part_number": null,
      "description": null,
      "qty": null,
      "material": null,
      "remarks": null
    }
  ]
}"""

PROMPT_BOM_BASIC = """Extract the Bill of Materials table from this engineering drawing.
For each row: sl_no, part_number, description, qty, material, remarks.
Use null (not empty string) for blank cells.
Return as JSON with a "bom" array. Return {"bom": []} if no table visible.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""


# ── Task 7: Notes ─────────────────────────────────────────────────────────────

PROMPT_NOTES_CONTROLLED = """Extract ONLY the notes and general annotations visible in this engineering drawing.

SCOPE: Extract ONLY text that is:
  - Explicitly labelled with NOTE: or NOTE 1:, NOTE 2: etc.
  - Numbered as a standalone note: 1. ..., 2. ...
  - Part of a "GENERAL NOTES" block

DO NOT include: part names, part numbers, dimension values, weld callout text,
tolerance standard references, or title block text.

Copy note text exactly as printed. Do not paraphrase.
If no qualifying notes are present, return {"notes": []}.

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

PROMPT_NOTES_BASIC = """Extract only the numbered or explicitly labelled notes from this engineering drawing.
Include only items labelled NOTE: or numbered as standalone notes (1., 2., etc.).
Do NOT include part names, dimensions, or weld annotations.
For each: number (if present), text (exact copy), type (general/inspection/process/tolerance/other).
Return as JSON with a "notes" array. Return {"notes": []} if none found.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""


# ─────────────────────────────────────────────────────────────────────────────
# HALLUCINATION DETECTION + REJECTION  (identical to LLaMA v3)
# ─────────────────────────────────────────────────────────────────────────────

def detect_and_reject_hallucinations(parsed: dict, raw_pdf_text: str) -> dict:
    """
    Cross-check extracted values against raw PDF text.
    Flagged values are NULLED in the output and marked with field_flagged=True,
    rather than being passed through silently.
    Identical logic to LLaMA v3.
    """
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
        found_in_pdf = val_clean in pdf_upper
        if not found_in_pdf:
            words       = val_clean.split()
            found_words = sum(1 for w in words if w in pdf_upper)
            threshold   = 0.6 if len(words) > 3 else 1.0
            if found_words < len(words) * threshold:
                flagged.append({
                    "field":          field_path,
                    "original_value": value,
                    "reason": (
                        f"{found_words}/{len(words)} words found in PDF text"
                        if len(words) > 1
                        else "value not found in PDF text"
                    )
                })
                obj[key]                = None
                obj[f"{key}_flagged"]   = True
                obj[f"{key}_original"]  = value

    tb = cleaned.get("title_block", {})
    if isinstance(tb, dict):
        for k in ["part_number", "drawing_number", "revision", "scale",
                  "sheet_number", "drawn_by", "checked_by", "approved_by",
                  "release_status", "description", "weight",
                  "tolerance_standard", "drawn_date", "checked_date",
                  "approved_date"]:
            check_and_null(tb, k, f"title_block.{k}")

    for i, row in enumerate(cleaned.get("bom", [])):
        if isinstance(row, dict):
            check_and_null(row, "part_number", f"bom[{i}].part_number")
            check_and_null(row, "description",  f"bom[{i}].description")

    for i, dim in enumerate(cleaned.get("dimensions", [])):
        if isinstance(dim, dict):
            check_and_null(dim, "raw_text", f"dimensions[{i}].raw_text")

    if checked == 0:         risk = "unknown"
    elif len(flagged) == 0:  risk = "low"
    elif len(flagged) / checked < 0.2: risk = "moderate"
    else:                    risk = "high"

    return {
        "cleaned_parsed":    cleaned,
        "hallucination_risk": risk,
        "flagged_values":    flagged,
        "checked_count":     checked,
        "flagged_count":     len(flagged),
    }


# ─────────────────────────────────────────────────────────────────────────────
# POST-PROCESSING  (identical to LLaMA v3)
# ─────────────────────────────────────────────────────────────────────────────

def postprocess_dimensions(parsed: dict, default_unit: str = None) -> dict:
    """
    Inject default unit (e.g. MM) where unit is null.
    Remove non-dimension entries (part names, descriptions with letters).
    """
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
            dim["unit"]        = default_unit
            dim["unit_source"] = "injected_from_drawing_header"
        cleaned.append(dim)
    result["dimensions"] = cleaned
    return result


def postprocess_gdt(parsed: dict) -> dict:
    """
    Remove plain dimension values that leaked into the GD&T output.
    """
    result  = copy.deepcopy(parsed)
    gdt     = result.get("gdt", [])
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
            has_symbol = bool(re.search(r"[⊥∥—○⊕↗⌒⌭⌀]", raw))
            if not has_symbol:
                print(f"    [postprocess] Removed dimension from GD&T: {raw!r}")
                continue
        if symbol in ("", "none") or symbol is None:
            raw = entry.get("raw_text") or ""
            if re.match(r"^\d+\.?\d*$", raw.strip()):
                print(f"    [postprocess] Removed plain number from GD&T: {raw!r}")
                continue
        cleaned.append(entry)
    result["gdt"] = cleaned
    return result


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT STABILITY  (identical to LLaMA v3)
# ─────────────────────────────────────────────────────────────────────────────

def test_output_stability(image_b64: str, prompt: str, runs: int = 3) -> dict:
    outputs = []
    print(f"        [stability] {runs} runs...")
    for _ in range(runs):
        raw    = call_nvidia_vision(image_b64, prompt)
        parsed = parse_json_response(raw)
        outputs.append(json.dumps(parsed, sort_keys=True))
    unique    = len(set(outputs))
    stability = (
        "stable"            if unique == 1 else
        "slightly_variable" if unique <= max(2, runs * 0.5) else
        "unstable"
    )
    return {"runs": runs, "unique_outputs": unique,
            "stability": stability, "all_identical": unique == 1}


# ─────────────────────────────────────────────────────────────────────────────
# TASK RUNNERS  (identical to LLaMA v3)
# ─────────────────────────────────────────────────────────────────────────────

def run_task(task_name: str, image_b64: str,
             prompt_controlled: str, prompt_basic: str,
             stability_runs: int = 1,
             postprocess_fn=None,
             pdf_text: str = "") -> dict:
    """
    Run one extraction task with both prompt styles.
    Applies post-processing and hallucination rejection after each call.
    """
    print(f"      -> Controlled prompt")
    raw_c    = call_nvidia_vision(image_b64, prompt_controlled)
    parsed_c = parse_json_response(raw_c)

    print(f"      -> Basic prompt")
    raw_b    = call_nvidia_vision(image_b64, prompt_basic)
    parsed_b = parse_json_response(raw_b)

    if postprocess_fn and "error" not in parsed_c:
        parsed_c = postprocess_fn(parsed_c)
    if postprocess_fn and "error" not in parsed_b:
        parsed_b = postprocess_fn(parsed_b)

    hall_c, hall_b = {}, {}
    if pdf_text and "error" not in parsed_c:
        hall_c   = detect_and_reject_hallucinations(parsed_c, pdf_text)
        parsed_c = hall_c.pop("cleaned_parsed", parsed_c)
    if pdf_text and "error" not in parsed_b:
        hall_b   = detect_and_reject_hallucinations(parsed_b, pdf_text)
        parsed_b = hall_b.pop("cleaned_parsed", parsed_b)

    result = {
        "task":             task_name,
        "controlled_prompt": {
            "raw_response":        raw_c,
            "parsed":              parsed_c,
            "json_valid":          "error" not in parsed_c,
            "hallucination_check": hall_c,
        },
        "basic_prompt": {
            "raw_response":        raw_b,
            "parsed":              parsed_b,
            "json_valid":          "error" not in parsed_b,
            "hallucination_check": hall_b,
        },
    }
    if stability_runs > 1:
        print(f"      -> Stability check ({stability_runs} runs)")
        result["stability"] = test_output_stability(
            image_b64, prompt_controlled, runs=stability_runs)
    return result


def run_title_block_task(page_img: Image.Image, crop_regions: dict,
                         dpi: int, stability_runs: int,
                         pdf_text: str) -> dict:
    """
    Title block: crop is the primary extraction, full page is comparison only.
    Identical to LLaMA v3.
    """
    print(f"      -> Primary: crop (title block region)")
    coords   = crop_regions.get("title_block", (0.60, 0.78, 1.00, 1.00))
    cropped  = crop_image(page_img, coords)
    crop_b64 = image_to_base64(cropped)

    raw_crop    = call_nvidia_vision(crop_b64, PROMPT_TITLE_BLOCK_CONTROLLED)
    parsed_crop = parse_json_response(raw_crop)
    hall_crop   = {}
    if pdf_text and "error" not in parsed_crop:
        hall_crop   = detect_and_reject_hallucinations(parsed_crop, pdf_text)
        parsed_crop = hall_crop.pop("cleaned_parsed", parsed_crop)

    print(f"      -> Secondary: full page (comparison only)")
    full_b64    = image_to_base64(page_img)
    raw_full    = call_nvidia_vision(full_b64, PROMPT_TITLE_BLOCK_CONTROLLED)
    parsed_full = parse_json_response(raw_full)
    hall_full   = {}
    if pdf_text and "error" not in parsed_full:
        hall_full   = detect_and_reject_hallucinations(parsed_full, pdf_text)
        parsed_full = hall_full.pop("cleaned_parsed", parsed_full)

    result = {
        "task":         "title_block",
        "primary_mode": "crop",
        "crop_result": {
            "mode":                "Crop",
            "raw_response":        raw_crop,
            "parsed":              parsed_crop,
            "json_valid":          "error" not in parsed_crop,
            "hallucination_check": hall_crop,
        },
        "full_page_result": {
            "mode":                "Full Page (comparison)",
            "raw_response":        raw_full,
            "parsed":              parsed_full,
            "json_valid":          "error" not in parsed_full,
            "hallucination_check": hall_full,
        },
        "controlled_prompt": {
            "raw_response":        raw_crop,
            "parsed":              parsed_crop,
            "json_valid":          "error" not in parsed_crop,
            "hallucination_check": hall_crop,
        },
        "basic_prompt": {
            "raw_response":        raw_full,
            "parsed":              parsed_full,
            "json_valid":          "error" not in parsed_full,
            "hallucination_check": hall_full,
        },
    }
    if stability_runs > 1:
        print(f"      -> Stability check ({stability_runs} runs)")
        result["stability"] = test_output_stability(
            crop_b64, PROMPT_TITLE_BLOCK_CONTROLLED, runs=stability_runs)
    return result


def run_full_page_vs_crop(page_img: Image.Image, dpi: int,
                          crop_regions: dict, pdf_text: str) -> dict:
    """Task 4 — Full Page vs Cropped Region Comparison. Identical to LLaMA v3."""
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
            "task": task_label, "parsed": parsed, "raw_response": raw,
            "json_valid": "error" not in parsed,
        }
    return results


def evaluate_output_reliability(task_results: list, pdf_text: str) -> dict:
    """Task 5 — Reliability scoring. Identical to LLaMA v3."""
    total = valid_json_count = null_used_count = 0
    hall_details      = []
    stability_results = []

    for result in task_results:
        for style in ["controlled_prompt", "basic_prompt"]:
            entry = result.get(style, {})
            if not entry:
                continue
            total  += 1
            parsed  = entry.get("parsed", {})
            if entry.get("json_valid"):
                valid_json_count += 1
            if "null" in json.dumps(parsed):
                null_used_count  += 1
            hc = entry.get("hallucination_check", {})
            if hc:
                hall_details.append(hc)
        if "stability" in result:
            stability_results.append(result["stability"])

    risks = [h.get("hallucination_risk", "unknown") for h in hall_details]
    overall_hall = (
        "unknown"  if not risks else
        "low"      if all(r == "low"  for r in risks) else
        "high"     if any(r == "high" for r in risks) else
        "moderate"
    )
    stabilities  = [s["stability"] for s in stability_results]
    overall_stab = (
        "not_tested"        if not stabilities else
        "stable"            if all(s == "stable" for s in stabilities) else
        "unstable"          if any(s == "unstable" for s in stabilities) else
        "slightly_variable"
    )
    json_rate = valid_json_count / total if total else 0
    return {
        "total_calls":            total,
        "valid_json_count":       valid_json_count,
        "valid_json_rate":        f"{valid_json_count}/{total}",
        "null_used_count":        null_used_count,
        "json_reliability_score": (
            "Good"     if json_rate == 1.0 else
            "Moderate" if json_rate >= 0.7 else
            "Weak"
        ),
        "hallucination_risk":    overall_hall,
        "hallucination_details": hall_details,
        "output_stability":      overall_stab,
        "stability_details":     stability_results,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PER-PAGE PIPELINE  (identical to LLaMA v3 — saves each task JSON immediately)
# ─────────────────────────────────────────────────────────────────────────────

def process_page(pdf_path: str, page_index: int, dpi: int,
                 crop_regions: dict, stability_runs: int,
                 out_dir: Path, progress_callback=None) -> dict:
    """
    Full 7-task extraction pipeline for one page.
    Each task result is saved to its own JSON file immediately after completion.
    """
    print(f"\n  -- Page {page_index} at {dpi} DPI --")

    page_img     = pdf_page_to_image(pdf_path, page_index=page_index, dpi=dpi)
    full_b64     = image_to_base64(page_img)
    pdf_text     = extract_plain_text(pdf_path, page_index=page_index)
    default_unit = extract_default_unit(pdf_text)
    if default_unit:
        print(f"    [unit] Drawing unit detected: {default_unit}")

    meta = {
        "page_index":    page_index,
        "dpi":           dpi,
        "image_size":    list(page_img.size),
        "default_unit":  default_unit,
        "pdf_path":      str(pdf_path),
        "model":         VISION_MODEL_ID,
    }

    # Task 1 — Title Block (crop primary)
    print(f"\n  [Task 1] Title Block")
    t1 = run_title_block_task(page_img, crop_regions, dpi, stability_runs, pdf_text)
    t1["meta"] = meta
    save_task_json(out_dir, "task1_title_block.json", t1)
    if progress_callback:
        progress_callback({"task_file": "task1_title_block.json", "task_key": "title_block", "data": t1})

    # Task 2 — Dimensions
    print(f"\n  [Task 2] Dimensions")
    dim_pp = lambda p: postprocess_dimensions(p, default_unit)
    t2 = run_task("dimensions", full_b64,
                  PROMPT_DIMENSIONS_CONTROLLED, PROMPT_DIMENSIONS_BASIC,
                  stability_runs=stability_runs,
                  postprocess_fn=dim_pp,
                  pdf_text=pdf_text)
    t2["meta"] = meta
    save_task_json(out_dir, "task2_dimensions.json", t2)
    if progress_callback:
        progress_callback({"task_file": "task2_dimensions.json", "task_key": "dimensions", "data": t2})

    # Task 3 — GD&T
    print(f"\n  [Task 3] GD&T / PMI")
    t3 = run_task("gdt", full_b64,
                  PROMPT_GDT_CONTROLLED, PROMPT_GDT_BASIC,
                  stability_runs=stability_runs,
                  postprocess_fn=postprocess_gdt,
                  pdf_text=pdf_text)
    t3["meta"] = meta
    save_task_json(out_dir, "task3_gdt.json", t3)
    if progress_callback:
        progress_callback({"task_file": "task3_gdt.json", "task_key": "gdt_pmi", "data": t3})

    # Task 4 — Full Page vs Crop
    print(f"\n  [Task 4] Full Page vs Cropped Regions")
    t4 = run_full_page_vs_crop(page_img, dpi, crop_regions, pdf_text)
    t4_out = {"meta": meta, "results": t4}
    save_task_json(out_dir, "task4_fullpage_vs_crop.json", t4_out)
    if progress_callback:
        progress_callback({"task_file": "task4_fullpage_vs_crop.json", "task_key": "full_vs_crop", "data": t4_out})

    # Task 5 — Reliability
    print(f"\n  [Task 5] Output Reliability")
    t5 = evaluate_output_reliability([t1, t2, t3], pdf_text)
    t5["meta"] = meta
    save_task_json(out_dir, "task5_reliability.json", t5)
    if progress_callback:
        progress_callback({"task_file": "task5_reliability.json", "task_key": "output_reliability", "data": t5})

    # Task 6 — BOM
    print(f"\n  [Task 6] BOM / Parts List")
    t6 = run_task("bom", full_b64,
                  PROMPT_BOM_CONTROLLED, PROMPT_BOM_BASIC,
                  stability_runs=stability_runs,
                  pdf_text=pdf_text)
    t6["meta"] = meta
    save_task_json(out_dir, "task6_bom.json", t6)
    if progress_callback:
        progress_callback({"task_file": "task6_bom.json", "task_key": "bom", "data": t6})

    # Task 7 — Notes
    print(f"\n  [Task 7] Drawing Notes")
    t7 = run_task("notes", full_b64,
                  PROMPT_NOTES_CONTROLLED, PROMPT_NOTES_BASIC,
                  stability_runs=stability_runs,
                  pdf_text=pdf_text)
    t7["meta"] = meta
    save_task_json(out_dir, "task7_notes.json", t7)
    if progress_callback:
        progress_callback({"task_file": "task7_notes.json", "task_key": "notes", "data": t7})

    return {
        "page_index": page_index,
        "dpi":        dpi,
        "out_dir":    str(out_dir),
        "tasks": {
            "task1_title_block":      t1,
            "task2_dimensions":       t2,
            "task3_gdt":              t3,
            "task4_fullpage_vs_crop": t4_out,
            "task5_reliability":      t5,
            "task6_bom":              t6,
            "task7_notes":            t7,
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY BUILDER  ← GEMMA-SPECIFIC model name and risk notes
# ─────────────────────────────────────────────────────────────────────────────

def build_summary(drawing_id: str, all_results: list,
                  out_base: Path) -> dict:
    """Build and save summary.json. Gemma-specific risk notes included."""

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
        matrix[f"dpi_{dpi}"] = {
            "model":                      VISION_MODEL_ID,
            "dpi":                        dpi,
            "title_block_extraction":     score(tasks.get("task1_title_block")),
            "dimension_extraction":       score(tasks.get("task2_dimensions")),
            "tolerance_parsing":          score(tasks.get("task2_dimensions")),
            "gdt_parsing":                score(tasks.get("task3_gdt")),
            "bom_extraction":             score(tasks.get("task6_bom")),
            "notes_extraction":           score(tasks.get("task7_notes")),
            "json_reliability":           t5.get("json_reliability_score", "Not tested"),
            "hallucination_control": (
                "Good"     if hall == "low"      else
                "Moderate" if hall == "moderate"  else
                "Weak"     if hall == "high"      else
                "Not tested"
            ),
            "output_stability":           t5.get("output_stability", "not_tested"),
            "output_folder":              str(out_base / f"dpi_{dpi}"),
        }

    summary = {
        "model":       VISION_MODEL_ID,
        "drawing_id":  drawing_id,
        "dpi_runs":    len(all_results),
        "output_base": str(out_base),
        "file_map": {
            f"dpi_{run['dpi']}": {
                t: str(out_base / f"dpi_{run['dpi']}" / f"{t}.json")
                for t in [
                    "task1_title_block", "task2_dimensions", "task3_gdt",
                    "task4_fullpage_vs_crop", "task5_reliability",
                    "task6_bom", "task7_notes"
                ]
            }
            for run in all_results
        },
        "model_comparison_matrix": matrix,
        # Gemma-specific known risks
        "gemma3_specific_risks": [
            "SigLIP 896px cap: dense A3 drawings compressed to 896px may lose fine text",
            "Pan-and-scan tile split: avoided by 896px cap but check crops for boundary artifacts",
            "Verbosity: Gemma 3 may prepend 'Here is the JSON' despite instructions — "
            "parse_json_response() handles this but check raw_response if parse fails",
            "GD&T symbol recognition: same limitation as LLaMA — ⊥ symbol may still "
            "be misidentified; run --runs 3 stability check for GD&T tasks",
            "JSON format: temperature=0 works for extraction; if you see repetitive "
            "output or looping, try temperature=0.2 with top_k=64",
        ],
        "improvements_applied": [
            "Title block: location anchor (bottom-right, ignore BOM)",
            "Title block: anti-hallucination field instructions",
            "Title block: crop is primary extraction mode",
            "Hallucination rejection: flagged values nulled in output",
            "GD&T: symbol reference table in prompt",
            "GD&T: plain dimension exclusion rule",
            "GD&T: post-processing removes plain numbers from gdt array",
            "Dimensions: unit injected from drawing header where null",
            "Dimensions: non-dimension entries filtered from output",
            "All prompts: system/user message split (Gemma verbosity suppressed)",
            "All prompts: hard JSON-only reminder at end",
            "BOM: null not empty string instruction",
            "Notes: scope boundary (only NOTE: or numbered items)",
            "Output: per-task JSON files, one folder per DPI",
        ]
    }

    save_task_json(out_base, "summary.json", summary)
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT  ← GEMMA-SPECIFIC output folder prefix
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Engineering Drawing Extractor v3 — Gemma 3 27B Vision (NVIDIA NIM)"
    )
    parser.add_argument("--pdf",         required=True,
                        help="Path to the engineering drawing PDF")
    parser.add_argument("--drawing-id",  default=None,
                        help="Drawing label (default: PDF filename stem)")
    parser.add_argument("--dpi",         type=int, default=None,
                        help="Single DPI (default: runs both 300 and 600)")
    parser.add_argument("--page",        type=int, default=None,
                        help="Single 0-based page index (default: all pages)")
    parser.add_argument("--runs",        type=int, default=1,
                        help="Stability test: N repeated calls per task")
    parser.add_argument("--crop-preset", default=DEFAULT_CROP_PRESET,
                        choices=list(CROP_PRESETS.keys()),
                        help=f"Crop region preset (default: {DEFAULT_CROP_PRESET})")

    args = parser.parse_args()

    pdf_path = args.pdf
    if not os.path.exists(pdf_path):
        print(f"ERROR: PDF not found: {pdf_path}")
        sys.exit(1)

    drawing_id   = args.drawing_id or Path(pdf_path).stem
    crop_regions = CROP_PRESETS[args.crop_preset]
    dpi_list     = [args.dpi] if args.dpi else DEFAULT_DPI_LIST
    total_pages  = get_page_count(pdf_path)

    if args.page is not None:
        if args.page >= total_pages:
            print(f"ERROR: --page {args.page} out of range "
                  f"(PDF has {total_pages} page(s))")
            sys.exit(1)
        pages_to_process = [args.page]
    else:
        pages_to_process = list(range(total_pages))

    # Create output folder structure (uses _gemma3_results suffix)
    out_paths = make_output_dirs(drawing_id, dpi_list)

    print(f"\n{'='*60}")
    print(f"  Engineering Drawing Extractor  v3  [Gemma 3]")
    print(f"  Model       : {VISION_MODEL_ID}")
    print(f"  PDF         : {pdf_path}")
    print(f"  Drawing ID  : {drawing_id}")
    print(f"  Total pages : {total_pages}  |  Processing: {pages_to_process}")
    print(f"  DPI runs    : {dpi_list}")
    print(f"  Image cap   : {MAX_IMAGE_PX}px (SigLIP native)")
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

        for pg in pages_to_process:
            result = process_page(
                pdf_path       = pdf_path,
                page_index     = pg,
                dpi            = dpi,
                crop_regions   = crop_regions,
                stability_runs = args.runs,
                out_dir        = dpi_dir,
            )
            result["drawing_id"] = drawing_id
            result["dpi"]        = dpi
            all_results.append(result)

    print(f"\n\nBuilding summary...")
    summary = build_summary(drawing_id, all_results, out_paths["base"])

    # Print final status
    print(f"\n{'='*60}")
    print(f"  Done. Results saved to: {out_paths['base'].resolve()}")
    print(f"\n  Folder structure:")
    for dpi in dpi_list:
        print(f"    dpi_{dpi}/")
        for t in ["task1_title_block", "task2_dimensions", "task3_gdt",
                  "task4_fullpage_vs_crop", "task5_reliability",
                  "task6_bom", "task7_notes"]:
            print(f"      {t}.json")
    print(f"    summary.json")

    print(f"\n  Model Comparison Matrix:")
    hdr = f"  {'DPI':<7} {'TitleBlk':<10} {'Dims':<10} {'GD&T':<10} {'BOM':<10} {'JSON':<10} {'Halluc':<10}"
    print(hdr)
    print(f"  {'─'*67}")
    for key, row in summary["model_comparison_matrix"].items():
        print(f"  {str(row['dpi']):<7} "
              f"{row['title_block_extraction']:<10} "
              f"{row['dimension_extraction']:<10} "
              f"{row['gdt_parsing']:<10} "
              f"{row['bom_extraction']:<10} "
              f"{row['json_reliability']:<10} "
              f"{row['hallucination_control']:<10}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()