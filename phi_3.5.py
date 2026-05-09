"""
Engineering Drawing Extractor — Microsoft Phi-3.5 Vision  (HuggingFace local)  v3
==================================================================================

THIS VERSION RUNS LOCALLY via HuggingFace Transformers.
NO API KEY REQUIRED. Model weights download from HuggingFace Hub on first run (~9GB).

FUNCTION REUSE vs LLaMA v3 (NVIDIA API version):
  COPIED EXACTLY (18 functions — fully model-agnostic):
    pdf_page_to_image, get_page_count, crop_image, extract_plain_text,
    extract_default_unit, make_output_dirs, save_task_json,
    parse_json_response, all 7 prompt strings (PROMPT_*), CROP_PRESETS,
    detect_and_reject_hallucinations, postprocess_dimensions, postprocess_gdt,
    test_output_stability (logic), run_task, run_title_block_task,
    run_full_page_vs_crop, evaluate_output_reliability, process_page

  COMPLETELY REPLACED (no overlap with NVIDIA version):
    call_nvidia_vision()     → run_phi35_inference()
                               Uses AutoModelForCausalLM + AutoProcessor locally.
                               No HTTP. No API key.
    image_to_base64()        → NOT USED. Phi-3.5 takes PIL Image objects directly.
    resize_if_needed()       → resize_for_phi35()
                               Returns PIL Image (not base64). 1344px cap.

  ADAPTED FOR PHI-3.5 LOCAL (6 sections):
    1. CONFIG            — HF model ID, num_crops, device, dtype settings
    2. MODEL LOADING     — load_model() — loads once, reused for all tasks
    3. run_phi35_inference() — local inference replacing call_nvidia_vision()
    4. make_output_dirs()   — _phi35_hf_results folder suffix
    5. build_summary()      — model name + local inference risk notes
    6. main()               — model load at startup, no API key check

CRITICAL PHI-3.5 HUGGINGFACE DIFFERENCES vs API version:
  - Image format:   PIL Image objects (not base64 PNG)
  - Prompt format:  <|image_1|> placeholder INSIDE the user message
                    Template applied with processor.tokenizer.apply_chat_template()
  - Chat template:  <|user|>\\n<|image_1|>\\n{prompt}<|end|>\\n<|assistant|>\\n
  - System message: Passed as {"role": "system", "content": "..."} — supported
  - num_crops:      4  (4 × 336px tiles = 1344px max — set in AutoProcessor)
  - trust_remote_code: True  (required for Phi-3.5 processor)
  - do_sample:      False  (greedy decoding — correct for structured extraction)
  - No API key needed. No network call during inference.

ALL v3 IMPROVEMENTS PRESENT (identical to all other extractors):
  1.  Title block — location anchor (bottom-right, ignore BOM)
  2.  Title block — anti-hallucination field instructions
  3.  Title block — crop is primary extraction mode
  4.  Hallucination rejection — flagged values nulled + marked
  5.  GD&T — symbol reference table
  6.  GD&T — plain dimension exclusion rule
  7.  GD&T — post-processing removes plain numbers
  8.  Dimensions — unit injected from drawing header
  9.  Dimensions — non-dimension entries filtered
  10. All prompts — hard JSON-only reminder at end
  11. BOM — null not empty string
  12. Notes — scope boundary
  13. Output — per-task JSON files, one folder per DPI

OUTPUT FOLDER:
  <drawing_id>_phi35_hf_results/
    dpi_300/
      task1_title_block.json
      task2_dimensions.json
      task3_gdt.json
      task4_fullpage_vs_crop.json
      task5_reliability.json
      task6_bom.json
      task7_notes.json
    dpi_600/
      (same 7 files)
    summary.json

HARDWARE REQUIREMENTS:
  GPU:  NVIDIA GPU with ≥8GB VRAM recommended (runs on 6GB with float16)
  CPU:  Slow but works — set DEVICE=cpu in CONFIG
  RAM:  ≥16GB system RAM for model loading

INSTALLATION:
  pip install torch torchvision transformers>=4.43.0 accelerate pillow pymupdf
  Optional (faster inference): pip install flash-attn --no-build-isolation

Usage:
    python phi35_drawing_extractor.py --pdf drawing.pdf
    python phi35_drawing_extractor.py --pdf drawing.pdf --dpi 300
    python phi35_drawing_extractor.py --pdf drawing.pdf --runs 3
    python phi35_drawing_extractor.py --pdf drawing.pdf --device cpu
    python phi35_drawing_extractor.py --pdf drawing.pdf --no-flash-attn
    python phi35_drawing_extractor.py --pdf drawing.pdf --page 1
"""

import argparse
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
import torch


# ─────────────────────────────────────────────────────────────────────────────
# COMPATIBILITY PATCH — DynamicCache (Phi-3.5 + transformers version mismatch)
# ─────────────────────────────────────────────────────────────────────────────
# Phi-3.5's custom modeling_phi3_v.py expects legacy DynamicCache API removed in
# transformers v4.41+. We restore: seen_tokens, get_max_length, get_usable_length.

def _patch_dynamic_cache():
    try:
        from transformers import DynamicCache
        patched = []
        # 1. Restore seen_tokens property
        if not hasattr(DynamicCache, "seen_tokens"):
            DynamicCache.seen_tokens = property(
                lambda self: self._seen_tokens
                if hasattr(self, "_seen_tokens")
                else getattr(self, "get_seq_length", lambda: 0)()
            )
            patched.append("seen_tokens")
        # 2. Restore get_max_length()
        if not hasattr(DynamicCache, "get_max_length"):
            def get_max_length(self):
                return self.get_seq_length()
            DynamicCache.get_max_length = get_max_length
            patched.append("get_max_length")
        # 3. Restore get_usable_length(seq_length) and get_usable_length(kv_len, layer_idx)
        if not hasattr(DynamicCache, "get_usable_length"):
            def get_usable_length(self, seq_length=None, layer_idx=0):
                return self.get_seq_length(layer_idx)
            DynamicCache.get_usable_length = get_usable_length
            patched.append("get_usable_length")
        if patched:
            print(f"  [patch] DynamicCache patched for Phi-3.5: {patched}")
    except Exception as e:
        print(f"  [patch] DynamicCache patch skipped: {e}")

_patch_dynamic_cache()


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  ← PHI-3.5 HUGGINGFACE SPECIFIC
# ─────────────────────────────────────────────────────────────────────────────

# HuggingFace model ID — downloads ~9GB weights on first run to ~/.cache/huggingface
HF_MODEL_ID = "microsoft/Phi-3.5-vision-instruct"

# num_crops: how many 336px tiles the vision encoder splits large images into.
# 4 = up to 1344px (4 × 336). Use 16 for very dense drawings if VRAM allows.
NUM_CROPS = 4

# Device: "cuda" for GPU, "cpu" for CPU (slow), "cuda:1" for second GPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Dtype: "auto" lets transformers pick (float16 on GPU, float32 on CPU)
TORCH_DTYPE = "auto"

# Flash attention: faster inference on Ampere+ GPUs (RTX 3000+, A100 etc.)
# Set to False if flash-attn is not installed or causes errors
USE_FLASH_ATTN = True

DEFAULT_DPI_LIST = [300, 600]

# Image size cap before passing to processor
# Phi-3.5 handles tiling internally via num_crops, but we still cap to
# avoid excessive memory usage. 1344px = 4 × 336px (num_crops=4 max resolution).
MAX_IMAGE_PX = 1344

# Generation settings — greedy decoding for deterministic structured output
MAX_NEW_TOKENS = 2048   # conservative for 4.2B model
DO_SAMPLE      = False  # greedy — same as do_sample=False in official examples

# ── Crop presets (identical to all other extractors) ─────────────────────────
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
# MODEL LOADING  ← HuggingFace specific — no equivalent in NVIDIA version
# ─────────────────────────────────────────────────────────────────────────────

# Global model/processor — loaded once at startup, reused for all tasks
_model     = None
_processor = None


def load_model(use_flash_attn: bool = USE_FLASH_ATTN) -> tuple:
    """
    Load Phi-3.5 Vision model and processor from HuggingFace Hub.
    Downloads ~9GB of weights on first run, cached in ~/.cache/huggingface.

    Returns (model, processor) ready for inference.

    Key loading parameters:
    - trust_remote_code=True : required — Phi-3.5 has custom vision code
    - torch_dtype="auto"     : float16 on GPU, float32 on CPU automatically
    - device_map="cuda"      : put entire model on GPU (use "auto" for multi-GPU)
    - _attn_implementation   : "flash_attention_2" if available, "eager" fallback
    - num_crops=4            : processor setting — 4 × 336px tiles = 1344px max
    """
    from transformers import AutoModelForCausalLM, AutoProcessor

    global _model, _processor

    if _model is not None and _processor is not None:
        return _model, _processor

    print(f"\n  [model] Loading {HF_MODEL_ID} ...")
    print(f"  [model] Device: {DEVICE}  |  dtype: {TORCH_DTYPE}  "
          f"|  flash_attn: {use_flash_attn}")
    print(f"  [model] First run will download ~9GB from HuggingFace Hub")

    # Determine attention implementation
    attn_impl = "flash_attention_2" if use_flash_attn else "eager"

    try:
        _model = AutoModelForCausalLM.from_pretrained(
            HF_MODEL_ID,
            device_map        = DEVICE,
            trust_remote_code = True,
            dtype             = TORCH_DTYPE,   # 'dtype' replaces deprecated 'torch_dtype'
            _attn_implementation = attn_impl,
        )
    except Exception as e:
        if use_flash_attn and "flash" in str(e).lower():
            print(f"  [model] flash_attention_2 unavailable ({e}), "
                  f"falling back to eager attention")
            _model = AutoModelForCausalLM.from_pretrained(
                HF_MODEL_ID,
                device_map        = DEVICE,
                trust_remote_code = True,
                dtype             = TORCH_DTYPE,
                _attn_implementation = "eager",
            )
        else:
            raise

    _processor = AutoProcessor.from_pretrained(
        HF_MODEL_ID,
        trust_remote_code = True,
        num_crops         = NUM_CROPS,   # 4 × 336px tiles = 1344px max resolution
    )

    print(f"  [model] Loaded successfully\n")
    return _model, _processor


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT FOLDER HELPERS  (identical to other extractors, _phi35_hf_results suffix)
# ─────────────────────────────────────────────────────────────────────────────

def make_output_dirs(drawing_id: str, dpi_list: list, output_root: Path | None = None) -> dict:
    """
    Create output folder structure.
    Uses '_phi35_hf_results' to distinguish from the NVIDIA API version.
    """
    root = output_root if output_root is not None else Path.cwd()
    base = root / f"{drawing_id}_phi35_hf_results"
    base.mkdir(parents=True, exist_ok=True)
    paths = {"base": base}
    for dpi in dpi_list:
        dpi_dir = base / f"dpi_{dpi}"
        dpi_dir.mkdir(exist_ok=True)
        paths[f"dpi_{dpi}"] = dpi_dir
    print(f"\n  Output folder: {base.resolve()}")
    return paths


def save_task_json(out_dir: Path, filename: str, data: dict):
    """Save one task result as JSON immediately after task completes."""
    filepath = out_dir / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"    [saved] {filepath}")


# ─────────────────────────────────────────────────────────────────────────────
# PDF → IMAGE HELPERS  (identical to all other extractors)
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


def resize_for_phi35(img: Image.Image,
                     max_px: int = MAX_IMAGE_PX) -> Image.Image:
    """
    Cap longest edge at max_px before passing to Phi-3.5 processor.

    DIFFERENT FROM NVIDIA VERSION: returns PIL Image, not base64.
    The HuggingFace processor accepts PIL Images directly.
    Phi-3.5 handles internal tiling (num_crops=4 → up to 1344px).
    Pre-resizing to 1344px prevents excessive memory on very large renderings.
    """
    w, h = img.size
    longest = max(w, h)
    if longest <= max_px:
        return img
    scale = max_px / longest
    new_w, new_h = int(w * scale), int(h * scale)
    print(f"    [resize] {w}x{h} -> {new_w}x{new_h} (Phi-3.5 cap: {max_px}px)")
    return img.resize((new_w, new_h), Image.LANCZOS)


def crop_image(img: Image.Image, region: tuple) -> Image.Image:
    """Identical to all other extractors."""
    w, h   = img.size
    left   = int(region[0] * w)
    top    = int(region[1] * h)
    right  = int(region[2] * w)
    bottom = int(region[3] * h)
    return img.crop((left, top, right, bottom))


def extract_plain_text(pdf_path: str, page_index: int = 0) -> str:
    """Identical to all other extractors."""
    doc  = fitz.open(pdf_path)
    page = doc[page_index]
    text = page.get_text("text")
    doc.close()
    return text


def extract_default_unit(pdf_text: str) -> str:
    """Identical to all other extractors."""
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
# LOCAL INFERENCE  ← COMPLETELY DIFFERENT FROM NVIDIA API VERSION
# ─────────────────────────────────────────────────────────────────────────────

def run_phi35_inference(image: Image.Image, user_prompt: str,
                        system_prompt: str = None) -> str:
    """
    Run local inference with Phi-3.5 Vision via HuggingFace Transformers.

    COMPLETELY DIFFERENT from call_nvidia_vision() in the NVIDIA version:
    - No HTTP request, no API key
    - Takes PIL Image directly (not base64)
    - Uses <|image_1|> placeholder in the prompt text
    - Applies Phi-3.5 chat template via processor.tokenizer.apply_chat_template()
    - Runs model.generate() locally on GPU/CPU

    Phi-3.5 chat format (applied by apply_chat_template):
        <|system|>
        {system_content}<|end|>
        <|user|>
        <|image_1|>
        {user_content}<|end|>
        <|assistant|>

    Returns the raw generated text string.
    """
    model, processor = load_model()

    # Resize image before passing to processor
    image = resize_for_phi35(image)

    # Build messages in the Phi-3.5 chat format.
    # <|image_1|> must appear INSIDE the user message content string.
    messages = []

    if system_prompt:
        messages.append({
            "role":    "system",
            "content": system_prompt,
        })

    # Image placeholder goes at the start of the user turn.
    # The processor maps <|image_1|> → the actual image tensor internally.
    messages.append({
        "role":    "user",
        "content": f"<|image_1|>\n{user_prompt}",
    })

    # Apply chat template — adds <|user|>, <|end|>, <|assistant|> tokens
    prompt_text = processor.tokenizer.apply_chat_template(
        messages,
        tokenize            = False,
        add_generation_prompt = True,   # adds <|assistant|>\n at the end
    )

    # Process image + prompt together
    # The processor handles image tokenisation and the <|image_1|> substitution
    inputs = processor(
        prompt_text,
        [image],              # list of PIL Images — one per <|image_N|> placeholder
        return_tensors = "pt",
    ).to(DEVICE)

    # Generate — greedy decoding (do_sample=False) for deterministic output
    with torch.no_grad():
        generate_ids = model.generate(
            **inputs,
            eos_token_id   = processor.tokenizer.eos_token_id,
            max_new_tokens = MAX_NEW_TOKENS,
            do_sample      = DO_SAMPLE,   # False = greedy
            use_cache      = True,        # explicitly enable KV cache
        )

    # Strip input tokens from generated output
    # generate_ids includes the prompt tokens; we want only the new tokens
    generate_ids = generate_ids[:, inputs["input_ids"].shape[1]:]

    # Decode to string
    response = processor.batch_decode(
        generate_ids,
        skip_special_tokens        = True,
        clean_up_tokenization_spaces = False,
    )[0]

    return response


def parse_json_response(raw: str) -> Any:
    """
    Identical to all other extractors — robust JSON extraction.
    Handles: clean JSON, ```json fences, JSON embedded in prose.
    """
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
# SYSTEM PROMPT  (Phi-3.5 specific — stricter for 4.2B model)
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a precision engineering drawing parser. "
    "Your response must contain ONLY the JSON object requested — "
    "nothing before it, nothing after it. "
    "No markdown formatting, no code fences, no bullet points, "
    "no explanations, no summaries, no preamble of any kind. "
    "Start your response with { and end with }. "
    "If a field is not visible or cannot be read, return null. "
    "Never guess. Never return empty strings — use null for absent values."
)


# ─────────────────────────────────────────────────────────────────────────────
# PROMPTS  (identical to all other extractors)
# ─────────────────────────────────────────────────────────────────────────────

PROMPT_TITLE_BLOCK_CONTROLLED = """Extract ALL title block information from this engineering drawing.

LOCATION: The title block is in the BOTTOM-RIGHT corner of this drawing.
DO NOT read the parts list or BOM table which may appear in the upper portion.
Focus ONLY on the bordered block containing PART NUMBER, SCALE, DRAWN BY,
CHECKED BY, APPROVED BY, WEIGHT, SHEET, DESCRIPTION fields.

CRITICAL FIELD RULES:
- part_number: copy the value next to "PART NUMBER:" in the title block only.
- tolerance_standard: copy the EXACT text printed. Do NOT substitute known
  standard names like ISO 2768 or ASME Y14.5.
- weight: copy the EXACT printed value including any brackets e.g. [.2].
- drawn_date / checked_date / approved_date: read each digit individually.
  Do not guess the year. If unclear, return null.
- drawn_by / checked_by / approved_by: copy only the 2-3 character initials.
  Do not invent initials.
- units: look for "ALL DIMNS ARE IN MM" or a UNITS field. Copy exactly.

RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT.

{
  "title_block": {
    "part_number": null, "drawing_number": null, "description": null,
    "revision": null, "material": null, "material_standard": null,
    "units": null, "scale": null, "sheet_number": null, "sheet_size": null,
    "weight": null, "volume": null, "drawn_by": null, "drawn_date": null,
    "checked_by": null, "checked_date": null, "approved_by": null,
    "approved_date": null, "release_status": null, "company_name": null,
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
Use null for absent fields. Never use empty string.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""

PROMPT_DIMENSIONS_CONTROLLED = """Extract ALL visible dimensions from this engineering drawing. Aim for 5-10.

RULES:
- Only extract lengths, widths, heights, diameters, radii, angles, threads.
- DO NOT include part names/numbers or BOM descriptions (e.g. M5X0.8mm_HEX_WELDNUT_DIN929).
- DO NOT include GD&T tolerance values (e.g. 0.4 A) — those belong in GD&T.
- For unit: if drawing says "ALL DIMNS ARE IN MM", set unit to "MM" for all.
- If unclear set status "uncertain". Never guess.
- Copy raw_text exactly as printed.

RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT.

{
  "dimensions": [
    {
      "raw_text": null, "value": null, "tolerance": null, "unit": null,
      "type": "linear | diameter | radius | angle | thread | null",
      "status": "clear | uncertain"
    }
  ]
}"""

PROMPT_DIMENSIONS_BASIC = """Extract 5 to 10 dimensions from this engineering drawing.
Only include actual dimension values (lengths, widths, heights, diameters, radii, angles, threads).
Do NOT include part descriptions, part names, or GD&T tolerance callouts.
For each: raw_text, value, tolerance, unit, type, status (clear/uncertain).
Return as JSON with a "dimensions" array.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""

PROMPT_GDT_CONTROLLED = """Extract ALL GD&T callouts, PMI annotations, weld symbols, and surface finish
callouts from this engineering drawing.

GD&T SYMBOL REFERENCE:
  ⊥ = perpendicularity    ∥ = parallelism    — = flatness
  ○ = circularity          ⌭ = cylindricity   ⊕ = position
  ↗ = angularity           ⌒ = profile        ⌀ = diameter

FEATURE CONTROL FRAME: rectangular box with symbol + tolerance + datum letters
(e.g. ⊥ | 0.4 | A) — extract symbol, tolerance, datums separately.

EXCLUSIONS:
- DO NOT include plain dimension values in the gdt array.
- Only include items with a GD&T symbol, weld symbol, or surface finish mark.
- If surface finish not visible return empty array — do NOT invent Ra values.

RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT.

{
  "gdt": [
    {
      "raw_text": null, "symbol": null, "tolerance": null,
      "datums": [], "modifier": null, "status": "clear | partial | uncertain"
    }
  ],
  "weld_symbols": [],
  "surface_finish": []
}"""

PROMPT_GDT_BASIC = """Extract all GD&T callouts, weld symbols, and surface finish symbols.
Do NOT include plain dimension numbers.
Common symbols: perpendicularity (⊥), flatness (—), position (⊕), parallelism (∥).
For each: raw_text, symbol name, tolerance, datums, modifier, status.
Return JSON with "gdt", "weld_symbols", "surface_finish" arrays.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""

PROMPT_BOM_CONTROLLED = """Extract the Bill of Materials (BOM) table from this engineering drawing.

RULES:
- Copy values exactly as printed.
- Blank cells → null. NEVER return empty string "".
- No BOM table visible → {"bom": []}.

RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT.

{
  "bom": [
    {
      "sl_no": null, "part_number": null, "description": null,
      "qty": null, "material": null, "remarks": null
    }
  ]
}"""

PROMPT_BOM_BASIC = """Extract the Bill of Materials table from this engineering drawing.
For each row: sl_no, part_number, description, qty, material, remarks.
Use null (not empty string) for blank cells.
Return JSON with a "bom" array. Return {"bom": []} if no table visible.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""

PROMPT_NOTES_CONTROLLED = """Extract ONLY the notes visible in this engineering drawing.

SCOPE — include ONLY:
  - Text labelled NOTE: or NOTE 1:, NOTE 2: etc.
  - Numbered standalone notes: 1. ..., 2. ...
  - Text in a "GENERAL NOTES" block.

DO NOT include: part names, dimensions, weld callouts, title block text.
Copy text exactly. Do not paraphrase.
No qualifying notes → {"notes": []}.

RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT.

{
  "notes": [
    {
      "number": null, "text": null,
      "type": "general | inspection | process | tolerance | other"
    }
  ]
}"""

PROMPT_NOTES_BASIC = """Extract only numbered or labelled notes from this engineering drawing.
Include only NOTE: items or numbered standalone notes.
Do NOT include part names, dimensions, or weld annotations.
For each: number (if present), text (exact), type.
Return JSON with a "notes" array. Return {"notes": []} if none found.
RESPOND WITH JSON ONLY. NO TEXT BEFORE OR AFTER THE JSON OBJECT."""


# ─────────────────────────────────────────────────────────────────────────────
# HALLUCINATION DETECTION + REJECTION  (identical to all other extractors)
# ─────────────────────────────────────────────────────────────────────────────

def detect_and_reject_hallucinations(parsed: dict, raw_pdf_text: str) -> dict:
    """Cross-check values against PDF text. Null flagged values. Model-agnostic."""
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
            words       = val_clean.split()
            found_words = sum(1 for w in words if w in pdf_upper)
            threshold   = 0.6 if len(words) > 3 else 1.0
            if found_words < len(words) * threshold:
                flagged.append({
                    "field":          field_path,
                    "original_value": value,
                    "reason": (
                        f"{found_words}/{len(words)} words found in PDF text"
                        if len(words) > 1 else "value not found in PDF text"
                    )
                })
                obj[key]               = None
                obj[f"{key}_flagged"]  = True
                obj[f"{key}_original"] = value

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

    if checked == 0:        risk = "unknown"
    elif not flagged:       risk = "low"
    elif len(flagged)/checked < 0.2: risk = "moderate"
    else:                   risk = "high"

    return {
        "cleaned_parsed":    cleaned,
        "hallucination_risk": risk,
        "flagged_values":    flagged,
        "checked_count":     checked,
        "flagged_count":     len(flagged),
    }


# ─────────────────────────────────────────────────────────────────────────────
# POST-PROCESSING  (identical to all other extractors)
# ─────────────────────────────────────────────────────────────────────────────

def postprocess_dimensions(parsed: dict, default_unit: str = None) -> dict:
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
            print(f"    [postprocess] Removed non-dimension: {raw!r}")
            continue
        if dim.get("unit") is None and default_unit:
            dim["unit"]        = default_unit
            dim["unit_source"] = "injected_from_drawing_header"
        cleaned.append(dim)
    result["dimensions"] = cleaned
    return result


def postprocess_gdt(parsed: dict) -> dict:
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
            if not re.search(r"[⊥∥—○⊕↗⌒⌭⌀]", raw):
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
# TASK RUNNERS  (adapted to use run_phi35_inference instead of call_nvidia_vision)
# ─────────────────────────────────────────────────────────────────────────────

def run_task(task_name: str, image: Image.Image,
             prompt_controlled: str, prompt_basic: str,
             stability_runs: int = 1,
             postprocess_fn=None,
             pdf_text: str = "") -> dict:
    """
    Run one extraction task with both prompt styles.

    DIFFERENCE FROM NVIDIA VERSION:
    Takes PIL Image instead of base64 string.
    Calls run_phi35_inference() instead of call_nvidia_vision().
    """
    print(f"      -> Controlled prompt")
    raw_c    = run_phi35_inference(image, prompt_controlled, SYSTEM_PROMPT)
    parsed_c = parse_json_response(raw_c)

    print(f"      -> Basic prompt")
    raw_b    = run_phi35_inference(image, prompt_basic, SYSTEM_PROMPT)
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
        outputs = []
        for _ in range(stability_runs):
            raw    = run_phi35_inference(image, prompt_controlled, SYSTEM_PROMPT)
            parsed = parse_json_response(raw)
            outputs.append(json.dumps(parsed, sort_keys=True))
        unique    = len(set(outputs))
        stability = (
            "stable"            if unique == 1 else
            "slightly_variable" if unique <= max(2, stability_runs * 0.5) else
            "unstable"
        )
        result["stability"] = {
            "runs": stability_runs, "unique_outputs": unique,
            "stability": stability, "all_identical": unique == 1,
        }

    return result


def run_title_block_task(page_img: Image.Image, crop_regions: dict,
                         dpi: int, stability_runs: int,
                         pdf_text: str) -> dict:
    """Title block: crop primary, full page comparison. PIL Image based."""
    print(f"      -> Primary: crop (title block region)")
    coords  = crop_regions.get("title_block", (0.60, 0.78, 1.00, 1.00))
    cropped = crop_image(page_img, coords)

    raw_crop    = run_phi35_inference(cropped, PROMPT_TITLE_BLOCK_CONTROLLED, SYSTEM_PROMPT)
    parsed_crop = parse_json_response(raw_crop)
    hall_crop   = {}
    if pdf_text and "error" not in parsed_crop:
        hall_crop   = detect_and_reject_hallucinations(parsed_crop, pdf_text)
        parsed_crop = hall_crop.pop("cleaned_parsed", parsed_crop)

    print(f"      -> Secondary: full page (comparison only)")
    raw_full    = run_phi35_inference(page_img, PROMPT_TITLE_BLOCK_CONTROLLED, SYSTEM_PROMPT)
    parsed_full = parse_json_response(raw_full)
    hall_full   = {}
    if pdf_text and "error" not in parsed_full:
        hall_full   = detect_and_reject_hallucinations(parsed_full, pdf_text)
        parsed_full = hall_full.pop("cleaned_parsed", parsed_full)

    result = {
        "task":         "title_block",
        "primary_mode": "crop",
        "crop_result": {
            "mode": "Crop", "raw_response": raw_crop, "parsed": parsed_crop,
            "json_valid": "error" not in parsed_crop, "hallucination_check": hall_crop,
        },
        "full_page_result": {
            "mode": "Full Page (comparison)", "raw_response": raw_full,
            "parsed": parsed_full, "json_valid": "error" not in parsed_full,
            "hallucination_check": hall_full,
        },
        "controlled_prompt": {
            "raw_response": raw_crop, "parsed": parsed_crop,
            "json_valid": "error" not in parsed_crop, "hallucination_check": hall_crop,
        },
        "basic_prompt": {
            "raw_response": raw_full, "parsed": parsed_full,
            "json_valid": "error" not in parsed_full, "hallucination_check": hall_full,
        },
    }

    if stability_runs > 1:
        print(f"      -> Stability check ({stability_runs} runs)")
        outputs = []
        for _ in range(stability_runs):
            raw    = run_phi35_inference(cropped, PROMPT_TITLE_BLOCK_CONTROLLED, SYSTEM_PROMPT)
            parsed = parse_json_response(raw)
            outputs.append(json.dumps(parsed, sort_keys=True))
        unique = len(set(outputs))
        result["stability"] = {
            "runs": stability_runs, "unique_outputs": unique,
            "stability": "stable" if unique == 1 else "slightly_variable" if unique <= max(2, stability_runs*0.5) else "unstable",
            "all_identical": unique == 1,
        }
    return result


def run_full_page_vs_crop(page_img: Image.Image, dpi: int,
                          crop_regions: dict, pdf_text: str) -> dict:
    """Task 4 — Full Page vs Crop. PIL Image based."""
    results = {}

    print(f"    [Mode A] Full page at {dpi} DPI")
    for task_label, prompt in [
        ("title_block", PROMPT_TITLE_BLOCK_CONTROLLED),
        ("dimensions",  PROMPT_DIMENSIONS_CONTROLLED),
        ("gdt",         PROMPT_GDT_CONTROLLED),
    ]:
        print(f"      Task: {task_label}")
        raw    = run_phi35_inference(page_img, prompt, SYSTEM_PROMPT)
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
        cropped = crop_image(page_img, coords)
        raw     = run_phi35_inference(cropped, prompt, SYSTEM_PROMPT)
        parsed  = parse_json_response(raw)
        results[f"crop_{region_name}"] = {
            "mode": "Crop", "region": region_name, "dpi": dpi,
            "task": task_label, "parsed": parsed, "raw_response": raw,
            "json_valid": "error" not in parsed,
        }
    return results


def evaluate_output_reliability(task_results: list, pdf_text: str) -> dict:
    """Identical to all other extractors."""
    total = valid_json_count = null_used_count = 0
    hall_details = []
    stability_results = []

    for result in task_results:
        for style in ["controlled_prompt", "basic_prompt"]:
            entry = result.get(style, {})
            if not entry:
                continue
            total += 1
            parsed = entry.get("parsed", {})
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
            "Moderate" if json_rate >= 0.7 else "Weak"
        ),
        "hallucination_risk":    overall_hall,
        "hallucination_details": hall_details,
        "output_stability":      overall_stab,
        "stability_details":     stability_results,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PER-PAGE PIPELINE  (adapted: uses PIL Images throughout instead of base64)
# ─────────────────────────────────────────────────────────────────────────────

def process_page(pdf_path: str, page_index: int, dpi: int,
                 crop_regions: dict, stability_runs: int,
                 out_dir: Path, progress_callback=None) -> dict:
    """Full 7-task pipeline. PIL Images passed directly to inference."""
    print(f"\n  -- Page {page_index} at {dpi} DPI --")

    page_img     = pdf_page_to_image(pdf_path, page_index=page_index, dpi=dpi)
    page_img     = resize_for_phi35(page_img)   # pre-resize full page image
    pdf_text     = extract_plain_text(pdf_path, page_index=page_index)
    default_unit = extract_default_unit(pdf_text)
    if default_unit:
        print(f"    [unit] Drawing unit detected: {default_unit}")

    meta = {
        "page_index":   page_index,
        "dpi":          dpi,
        "image_size":   list(page_img.size),
        "default_unit": default_unit,
        "pdf_path":     str(pdf_path),
        "model":        HF_MODEL_ID,
        "device":       DEVICE,
        "num_crops":    NUM_CROPS,
    }

    print(f"\n  [Task 1] Title Block")
    t1 = run_title_block_task(page_img, crop_regions, dpi, stability_runs, pdf_text)
    t1["meta"] = meta
    save_task_json(out_dir, "task1_title_block.json", t1)
    if progress_callback:
        progress_callback({"task_file": "task1_title_block.json", "task_key": "title_block", "data": t1})

    print(f"\n  [Task 2] Dimensions")
    dim_pp = lambda p: postprocess_dimensions(p, default_unit)
    t2 = run_task("dimensions", page_img,
                  PROMPT_DIMENSIONS_CONTROLLED, PROMPT_DIMENSIONS_BASIC,
                  stability_runs=stability_runs, postprocess_fn=dim_pp,
                  pdf_text=pdf_text)
    t2["meta"] = meta
    save_task_json(out_dir, "task2_dimensions.json", t2)
    if progress_callback:
        progress_callback({"task_file": "task2_dimensions.json", "task_key": "dimensions", "data": t2})

    print(f"\n  [Task 3] GD&T / PMI")
    t3 = run_task("gdt", page_img,
                  PROMPT_GDT_CONTROLLED, PROMPT_GDT_BASIC,
                  stability_runs=stability_runs, postprocess_fn=postprocess_gdt,
                  pdf_text=pdf_text)
    t3["meta"] = meta
    save_task_json(out_dir, "task3_gdt.json", t3)
    if progress_callback:
        progress_callback({"task_file": "task3_gdt.json", "task_key": "gdt_pmi", "data": t3})

    print(f"\n  [Task 4] Full Page vs Cropped Regions")
    t4     = run_full_page_vs_crop(page_img, dpi, crop_regions, pdf_text)
    t4_out = {"meta": meta, "results": t4}
    save_task_json(out_dir, "task4_fullpage_vs_crop.json", t4_out)
    if progress_callback:
        progress_callback({"task_file": "task4_fullpage_vs_crop.json", "task_key": "full_vs_crop", "data": t4_out})

    print(f"\n  [Task 5] Output Reliability")
    t5 = evaluate_output_reliability([t1, t2, t3], pdf_text)
    t5["meta"] = meta
    save_task_json(out_dir, "task5_reliability.json", t5)
    if progress_callback:
        progress_callback({"task_file": "task5_reliability.json", "task_key": "output_reliability", "data": t5})

    print(f"\n  [Task 6] BOM / Parts List")
    t6 = run_task("bom", page_img,
                  PROMPT_BOM_CONTROLLED, PROMPT_BOM_BASIC,
                  stability_runs=stability_runs, pdf_text=pdf_text)
    t6["meta"] = meta
    save_task_json(out_dir, "task6_bom.json", t6)
    if progress_callback:
        progress_callback({"task_file": "task6_bom.json", "task_key": "bom", "data": t6})

    print(f"\n  [Task 7] Drawing Notes")
    t7 = run_task("notes", page_img,
                  PROMPT_NOTES_CONTROLLED, PROMPT_NOTES_BASIC,
                  stability_runs=stability_runs, pdf_text=pdf_text)
    t7["meta"] = meta
    save_task_json(out_dir, "task7_notes.json", t7)
    if progress_callback:
        progress_callback({"task_file": "task7_notes.json", "task_key": "notes", "data": t7})

    return {
        "page_index": page_index, "dpi": dpi, "out_dir": str(out_dir),
        "tasks": {
            "task1_title_block":      t1, "task2_dimensions":  t2,
            "task3_gdt":              t3, "task4_fullpage_vs_crop": t4_out,
            "task5_reliability":      t5, "task6_bom":         t6,
            "task7_notes":            t7,
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY BUILDER  ← PHI-3.5 HF specific
# ─────────────────────────────────────────────────────────────────────────────

def build_summary(drawing_id: str, all_results: list,
                  out_base: Path) -> dict:

    def score(task_data: dict) -> str:
        if not task_data: return "Not tested"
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
            "model":                      HF_MODEL_ID,
            "inference_backend":          "HuggingFace Transformers (local)",
            "device":                     DEVICE,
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
        "model":              HF_MODEL_ID,
        "inference_backend":  "HuggingFace Transformers (local)",
        "device":             DEVICE,
        "num_crops":          NUM_CROPS,
        "drawing_id":         drawing_id,
        "dpi_runs":           len(all_results),
        "output_base":        str(out_base),
        "file_map": {
            f"dpi_{run['dpi']}": {
                t: str(out_base / f"dpi_{run['dpi']}" / f"{t}.json")
                for t in ["task1_title_block", "task2_dimensions", "task3_gdt",
                          "task4_fullpage_vs_crop", "task5_reliability",
                          "task6_bom", "task7_notes"]
            }
            for run in all_results
        },
        "model_comparison_matrix": matrix,
        "phi35_hf_specific_notes": [
            "Runs locally — no API key, no cloud dependency",
            "First run downloads ~9GB model weights from HuggingFace Hub",
            "4.2B params — smallest model; higher hallucination risk on complex drawings",
            "JSON truncation risk: MAX_NEW_TOKENS=2048; check json_valid flag",
            "num_crops=4: 1344px max effective resolution via 4×336px tiling",
            "GPU required for reasonable speed; CPU inference is very slow",
            "do_sample=False (greedy) is correct for structured extraction",
            "trust_remote_code=True is required — Phi-3.5 has custom vision code",
        ],
        "improvements_applied": [
            "Title block: location anchor (bottom-right, ignore BOM)",
            "Title block: anti-hallucination field instructions",
            "Title block: crop is primary extraction mode",
            "Hallucination rejection: flagged values nulled in output",
            "GD&T: symbol reference table in prompt",
            "GD&T: plain dimension exclusion rule",
            "GD&T: post-processing removes plain numbers",
            "Dimensions: unit injected from drawing header",
            "Dimensions: non-dimension entries filtered",
            "All prompts: hard JSON-only reminder at end",
            "BOM: null not empty string",
            "Notes: scope boundary",
            "Output: per-task JSON files, one folder per DPI",
        ]
    }

    save_task_json(out_base, "summary.json", summary)
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Engineering Drawing Extractor v3 — Phi-3.5 Vision (HuggingFace local)"
    )
    parser.add_argument("--pdf",         required=True)
    parser.add_argument("--drawing-id",  default=None)
    parser.add_argument("--dpi",         type=int, default=None,
                        help="Single DPI (default: 300 and 600)")
    parser.add_argument("--page",        type=int, default=None,
                        help="Single 0-based page index (default: all pages)")
    parser.add_argument("--runs",        type=int, default=1,
                        help="Stability test: N repeated calls per task")
    parser.add_argument("--crop-preset", default=DEFAULT_CROP_PRESET,
                        choices=list(CROP_PRESETS.keys()))
    parser.add_argument("--device",      default=None,
                        help="Override device: cuda / cuda:0 / cpu")
    parser.add_argument("--no-flash-attn", action="store_true",
                        help="Disable flash attention (use if not installed)")

    args = parser.parse_args()

    # Apply CLI overrides
    global DEVICE, USE_FLASH_ATTN
    if args.device:
        DEVICE = args.device
    if args.no_flash_attn:
        USE_FLASH_ATTN = False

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

    # Load model once at startup — reused for all tasks and all pages
    load_model(use_flash_attn=USE_FLASH_ATTN)

    out_paths = make_output_dirs(drawing_id, dpi_list)

    print(f"\n{'='*60}")
    print(f"  Engineering Drawing Extractor  v3  [Phi-3.5 Vision / HF local]")
    print(f"  Model       : {HF_MODEL_ID}")
    print(f"  Backend     : HuggingFace Transformers (local inference)")
    print(f"  Device      : {DEVICE}")
    print(f"  num_crops   : {NUM_CROPS}  (max {NUM_CROPS*336}px effective)")
    print(f"  Flash attn  : {USE_FLASH_ATTN}")
    print(f"  PDF         : {pdf_path}")
    print(f"  Drawing ID  : {drawing_id}")
    print(f"  Total pages : {total_pages}  |  Processing: {pages_to_process}")
    print(f"  DPI runs    : {dpi_list}")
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
                pdf_path=pdf_path, page_index=pg, dpi=dpi,
                crop_regions=crop_regions, stability_runs=args.runs,
                out_dir=dpi_dir,
            )
            result["drawing_id"] = drawing_id
            result["dpi"]        = dpi
            all_results.append(result)

    print(f"\n\nBuilding summary...")
    summary = build_summary(drawing_id, all_results, out_paths["base"])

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