"""Prompt templates for evaluation tasks."""

TITLE_BLOCK = {
    "basic": "Extract title block fields as JSON. Use null for missing values.",
    "controlled": (
        "Return ONLY valid JSON in this structure: "
        "{'title_block': {'part_number': str|null, 'drawing_number': str|null, 'revision': str|null, "
        "'material': str|null, 'units': str|null, 'scale': str|null, 'sheet_number': str|null}}. "
        "Use null when unclear. Do not guess."
    ),
}

DIMENSIONS = {
    "basic": "Extract 5-10 dimensions and tolerances as JSON.",
    "controlled": (
        "Return ONLY valid JSON in this structure: "
        "{'dimensions':[{'raw_text': str, 'value': str|null, 'tolerance': str|null, "
        "'unit': str|null, 'type': 'linear|diameter|radius|angle|other', "
        "'status': 'clear|uncertain'}]}. Do not guess."
    ),
}

GDT_PMI = {
    "basic": "Extract GD&T/PMI callouts as JSON.",
    "controlled": (
        "Return ONLY valid JSON in this structure: "
        "{'gdt':[{'raw_text': str, 'symbol': str|null, 'tolerance': str|null, "
        "'datums': [str]|null, 'status': 'clear|partial|uncertain'}]}. Do not guess."
    ),
}

RELIABILITY = {
    "basic": "Return strict JSON and use null for missing fields.",
    "controlled": "Return strict parseable JSON only. No markdown.",
}

PROMPTS = {
    "title_block": TITLE_BLOCK,
    "dimensions": DIMENSIONS,
    "gdt_pmi": GDT_PMI,
    "output_reliability": RELIABILITY,
}


def get_prompt(task_key: str, style: str, input_mode: str = "full") -> str:
    mode = "FULL PAGE INPUT" if input_mode == "full" else "CROPPED REGION INPUT"
    body = PROMPTS.get(task_key, {}).get(style, PROMPTS.get(task_key, {}).get("controlled", ""))
    return f"{mode}\n{body}"


# ─────────────────────────────────────────────────────────────────────────────
# VLM CLASSIFICATION PROMPT  (hybrid annotation pipeline)
# ─────────────────────────────────────────────────────────────────────────────

VLM_ANNOTATION_CLASSIFIER = """\
You are an expert mechanical engineering drawing inspection assistant.

You will receive a cropped region from a mechanical engineering drawing.
The crop may contain a front view, side view, top view, section view, detail view,
isometric view, hole callout, GD&T frame, or datum reference.

Your task is to identify ALL engineering annotation items visible in the crop.

Classify each item into one of these categories:
  dimension     — size, length, radius, diameter, hole size, angle, thickness, distance, TYP callout
  tolerance     — ±, +0/-0.2, upper/lower variation
  gdt_fcf       — feature control frame, geometric tolerance symbol with frame, datum reference frame
  datum         — standalone datum label A / B / C attached to a feature
  needs_review  — uncertain or partial annotation

IMPORTANT RULES:
1. Extract ONLY engineering annotations from the drawing body.
2. Do NOT extract title block, BOM, revision table, part numbers, dates, sheet numbers.
3. Dimensions: any value with arrows, extension lines, Ø, R, °, THK, TYP.
4. Tolerances: any value with ±, +0/-x, or stacked +upper/-lower.
5. GD&T: any feature control frame containing a geometric symbol (⌖ ⏊ ⏥ ∥ ○ ⌭ etc.).
6. Datum: standalone A/B/C labels attached to features (not grid letters).
7. Preserve raw_text exactly as seen. Do NOT hallucinate values.
8. If uncertain, include item as needs_review.

Return ONLY valid JSON, no explanation, no markdown fences.

JSON format:
{
  "crop_id": "<provided>",
  "view_type": "<front_view|side_view|top_view|section_view|detail_view|isometric_view|unknown>",
  "items": [
    {
      "category": "<dimension|tolerance|gdt_fcf|datum|needs_review>",
      "raw_text": "<exact text from drawing>",
      "parsed": {
        "type": "<linear|diameter|radius|angle|thickness|typical|plus_minus|upper_lower|gdt_frame|datum_label>",
        "value": "<numeric value if applicable>",
        "unit": "mm",
        "symbol": "<GD&T symbol if applicable>",
        "tolerance": "<tolerance value if applicable>",
        "datums": ["A"],
        "diameter_modifier": false
      },
      "bbox_estimate": {"x0": 0, "y0": 0, "x1": 0, "y1": 0},
      "confidence": 0.90,
      "status": "<clear|needs_review|uncertain>"
    }
  ]
}
"""


def get_annotation_classifier_prompt(crop_id: str = "CROP-001") -> str:
    """Return the VLM annotation classification prompt with the crop_id injected."""
    return VLM_ANNOTATION_CLASSIFIER.replace("<provided>", crop_id)


# ─────────────────────────────────────────────────────────────────────────────
# VLM TITLE BLOCK EXTRACTION PROMPT
# ─────────────────────────────────────────────────────────────────────────────

VLM_TITLE_BLOCK_EXTRACTOR = """\
You are an expert engineering drawing title block extraction assistant.

You will receive a cropped image of the TITLE BLOCK section of a mechanical engineering drawing.

Your task: Extract EVERY visible field and its value from the title block.

Common fields (extract ALL that are visible, plus any others):
- part_number, drawing_number, description, title
- material, material_standard, surface_finish
- drawn_by, drawn_date, checked_by, checked_date, approved_by, approved_date
- revision, scale, sheet_number, sheet_size, units, weight, tolerance_general
- company, project, standard, treatment, hardness, finish

Rules:
1. Normalize field labels to snake_case (e.g. "Part Number" -> "part_number")
2. Include ALL visible fields even if not listed above
3. Use null only when a label IS visible but value is blank/illegible
4. Do NOT hallucinate or invent values - only report what is visible
5. raw_text_lines: list every visible text string in reading order
6. Return ONLY valid JSON, no markdown fences, no explanation

JSON format:
{
  "fields": {
    "part_number": "<value or null>",
    "drawing_number": "<value or null>",
    "description": "<value or null>",
    "revision": "<value or null>",
    "material": "<value or null>",
    "drawn_by": "<value or null>",
    "drawn_date": "<value or null>",
    "checked_by": "<value or null>",
    "checked_date": "<value or null>",
    "approved_by": "<value or null>",
    "approved_date": "<value or null>",
    "scale": "<value or null>",
    "sheet_number": "<value or null>",
    "sheet_size": "<value or null>",
    "units": "<value or null>",
    "weight": "<value or null>",
    "tolerance_general": "<value or null>",
    "company": "<value or null>"
  },
  "raw_text_lines": ["<line1>", "<line2>"]
}
"""


def get_title_block_prompt() -> str:
    """Return the VLM title block extraction prompt."""
    return VLM_TITLE_BLOCK_EXTRACTOR

