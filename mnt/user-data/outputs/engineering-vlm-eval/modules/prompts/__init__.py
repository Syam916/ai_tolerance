"""
modules/prompts/__init__.py
Prompt templates for all extraction tasks.
Two styles: "basic" (simple instruction) and "controlled" (strict JSON schema + rules).
"""

# ─────────────────────────────────────────────────────────────────────────────
# TASK 1 — Title Block Extraction
# ─────────────────────────────────────────────────────────────────────────────

TITLE_BLOCK_BASIC = """
You are an engineering drawing analysis assistant.

Look at this engineering drawing image and extract all information from the title block (usually in the lower-right corner).

Return a JSON object with these fields:
- part_number
- drawing_number
- revision
- material
- units
- scale
- sheet_number
- title
- company
- date
- drawn_by
- checked_by
- approved_by

If a field is not visible or not present, use null.
"""

TITLE_BLOCK_CONTROLLED = """
You are a precision engineering drawing parser. Your ONLY job is to extract title block data.

RULES:
1. Output ONLY a valid JSON object — no markdown, no explanation, no preamble.
2. Use EXACTLY the field names listed below.
3. Copy values EXACTLY as written — do not correct or infer.
4. If a field is missing, illegible, or absent: use null (not "", not "N/A").
5. Do NOT guess or hallucinate values.

OUTPUT SCHEMA:
{
  "part_number": string | null,
  "drawing_number": string | null,
  "revision": string | null,
  "material": string | null,
  "units": string | null,
  "scale": string | null,
  "sheet_number": string | null,
  "title": string | null,
  "company": string | null,
  "date": string | null,
  "drawn_by": string | null,
  "checked_by": string | null,
  "approved_by": string | null
}

Examine the title block region (typically lower-right corner) and return ONLY the JSON.
"""

# ─────────────────────────────────────────────────────────────────────────────
# TASK 2 — Dimension & Tolerance Extraction
# ─────────────────────────────────────────────────────────────────────────────

DIMENSIONS_BASIC = """
You are an engineering drawing analysis assistant.

Look at this engineering drawing and extract dimensions and tolerances.

Find 5 to 10 representative dimensions. For each, return:
- observed_text: exactly what is written on the drawing
- nominal_value: the central/base number
- tolerance: the tolerance value (e.g., ±0.05, +0.10/-0.00)
- unit: mm, inch, degree, etc.
- type: linear, diameter, radius, angle, or other

Return a JSON array of dimension objects.
"""

DIMENSIONS_CONTROLLED = """
You are a precision engineering drawing parser specializing in dimensional data.

RULES:
1. Output ONLY a valid JSON object — no markdown, no explanation, no preamble.
2. Extract 5 to 10 dimensions. Prioritize variety: include linear, diameter (⌀), radius (R), angle dimensions if present.
3. Copy observed_text EXACTLY as written on the drawing — preserve symbols (⌀, R, °).
4. If tolerance is not shown, set tolerance to null (do NOT assume ±0).
5. If the unit is not marked, infer from title block units or set null.
6. Do NOT guess values not visible in the image.

OUTPUT SCHEMA:
{
  "dimensions": [
    {
      "observed_text": string,
      "nominal_value": number | null,
      "tolerance": string | null,
      "unit": string | null,
      "type": "linear" | "diameter" | "radius" | "angle" | "other",
      "location_hint": string | null
    }
  ]
}

Return ONLY the JSON.
"""

# ─────────────────────────────────────────────────────────────────────────────
# TASK 3 — GD&T / PMI Extraction
# ─────────────────────────────────────────────────────────────────────────────

GDT_BASIC = """
You are an engineering drawing analysis assistant.

Look at this engineering drawing and extract all GD&T (Geometric Dimensioning and Tolerancing) or PMI (Product Manufacturing Information) callouts.

For each callout, return:
- symbol: the GD&T symbol (e.g., ⊥, ∥, ○, ◯, ⌖, ⏤, ▽, ◇, ⌓)
- tolerance_value: the tolerance number
- diameter_modifier: true if ⌀ precedes tolerance
- datum_references: list of datum letters (A, B, C, etc.)
- material_condition: MMC (M), LMC (L), or RFS if shown
- feature_control_frame: the full text of the feature control frame

Return a JSON array.
"""

GDT_CONTROLLED = """
You are a precision engineering drawing parser specializing in GD&T / PMI callouts per ASME Y14.5.

RULES:
1. Output ONLY a valid JSON object — no markdown, no explanation, no preamble.
2. Extract ALL feature control frames visible in the image.
3. Use standard GD&T symbol names for the "symbol" field (see mapping below).
4. Copy tolerance_value as a number where possible.
5. datum_references must be a list (e.g., ["A", "B"]) — never a string.
6. If a field is absent, use null. Do NOT guess.

SYMBOL NAME MAPPING:
⊥ → "perpendicularity"
∥ → "parallelism"
∠ → "angularity"
○ or ◯ → "circularity"
⌭ → "cylindricity"
⌓ → "profile_of_a_surface"
⌒ → "profile_of_a_line"
⏤ → "flatness"
— → "straightness"
⌖ → "position"
◎ → "concentricity"
≡ → "symmetry"
↗ → "circular_runout"
⇗ → "total_runout"

OUTPUT SCHEMA:
{
  "gdt_callouts": [
    {
      "symbol": string | null,
      "tolerance_value": number | null,
      "diameter_modifier": boolean,
      "datum_references": [string] | null,
      "material_condition": "MMC" | "LMC" | "RFS" | null,
      "feature_control_frame": string | null,
      "location_hint": string | null
    }
  ]
}

Return ONLY the JSON.
"""

# ─────────────────────────────────────────────────────────────────────────────
# TASK 4 — Full Page vs Cropped (reuses above prompts with mode annotation)
# ─────────────────────────────────────────────────────────────────────────────

FULL_VS_CROP_NOTE_FULL = """
NOTE: You are receiving a FULL-PAGE image of the engineering drawing.
"""

FULL_VS_CROP_NOTE_CROP = """
NOTE: You are receiving a CROPPED REGION of the engineering drawing.
Focus only on what is visible in this cropped area.
"""

# ─────────────────────────────────────────────────────────────────────────────
# TASK 5 — Structured Output Reliability Check
# ─────────────────────────────────────────────────────────────────────────────

RELIABILITY_CONTROLLED = """
You are a precision engineering drawing parser.

Extract the following from the engineering drawing. Return ONLY valid JSON — no markdown fences, no text before or after.

The response MUST be parseable by Python's json.loads() with zero modifications.

Rules:
- Use null for missing/unclear fields — never use "", "N/A", "unknown", or omit keys.
- Numeric values must be actual numbers, not strings (e.g., 25.0 not "25.0").
- Boolean values must be true or false (not "true"/"false").
- All strings must use double quotes.
- No trailing commas.

{
  "title_block": {
    "part_number": null,
    "drawing_number": null,
    "revision": null,
    "material": null,
    "units": null,
    "scale": null
  },
  "dimension_count": 0,
  "gdt_callout_count": 0,
  "has_multiple_views": false,
  "confidence": "high" | "medium" | "low"
}
"""

# ─────────────────────────────────────────────────────────────────────────────
# Prompt registry — accessed by key
# ─────────────────────────────────────────────────────────────────────────────

PROMPTS = {
    "title_block": {
        "basic": TITLE_BLOCK_BASIC,
        "controlled": TITLE_BLOCK_CONTROLLED,
    },
    "dimensions": {
        "basic": DIMENSIONS_BASIC,
        "controlled": DIMENSIONS_CONTROLLED,
    },
    "gdt_pmi": {
        "basic": GDT_BASIC,
        "controlled": GDT_CONTROLLED,
    },
    "output_reliability": {
        "basic": RELIABILITY_CONTROLLED,
        "controlled": RELIABILITY_CONTROLLED,
    },
}


def get_prompt(task_key: str, style: str, input_mode: str = "full") -> str:
    """
    Return the prompt string for a given task and style.

    Args:
        task_key: "title_block" | "dimensions" | "gdt_pmi" | "output_reliability"
        style: "basic" | "controlled"
        input_mode: "full" | "crop"
    """
    task_prompts = PROMPTS.get(task_key, {})
    base_prompt = task_prompts.get(style, task_prompts.get("controlled", ""))

    mode_note = FULL_VS_CROP_NOTE_FULL if input_mode == "full" else FULL_VS_CROP_NOTE_CROP
    return mode_note.strip() + "\n\n" + base_prompt.strip()
