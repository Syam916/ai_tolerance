"""
modules/rule_classifier.py
Regex + rule-based classifier for engineering drawing annotations.
Classifies text into: dimension | tolerance | gdt_fcf | datum | needs_review
"""
from __future__ import annotations

import re
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# OCR NORMALIZATION
# ─────────────────────────────────────────────────────────────────────────────

_SPACE_DECIMAL_RE = re.compile(r'(\d)\s+\.\s*(\d)')   # "5 . 3" or "5 .3" → "5.3"
_DECIMAL_SPACE_RE = re.compile(r'(\d)\.\s+(\d)')      # "5. 3" → "5.3"
_SPACE_COMMA_RE   = re.compile(r'(\d)\s+,\s+(\d)')    # "5 , 3" → "5.3"
_MULTI_SPACE_RE   = re.compile(r' {2,}')               # collapse multi-space
# OCR sometimes reads ⌀ as 0 inside FCF frames; normalise known mis-reads
_OCR_SYMBOL_MAP = [
    (re.compile(r'\b0\.'),   'Ø.'),   # leading 0 before decimal in FCF context
]


def _normalize_ocr(text: str) -> str:
    """Light normalisation of common OCR artifacts before classification."""
    t = _SPACE_DECIMAL_RE.sub(r'\1.\2', text)   # "5 . 3" or "5 .3" → "5.3"
    t = _DECIMAL_SPACE_RE.sub(r'\1.\2', t)      # "5. 3" → "5.3"
    t = _SPACE_COMMA_RE.sub(r'\1.\2', t)        # "5 , 3" → "5.3"
    t = _MULTI_SPACE_RE.sub(' ', t).strip()
    return t


# ─────────────────────────────────────────────────────────────────────────────
# EXCLUSION PATTERNS  (title block / BOM / metadata)
# ─────────────────────────────────────────────────────────────────────────────

_EXCLUDE_PHRASES = {
    "part number", "part no", "drawing number", "drawing no",
    "scale", "nts", "date", "sheet", "sheet no", "sheet number",
    "revision", "rev", "qty", "quantity", "description",
    "material", "weight", "volume", "tolerance", "copyright",
    "drawn", "checked", "approved", "ecn",
    "title", "company", "supplier", "inspection",
    "note", "notes", "all dims", "all dimensions", "unless",
    "proto", "release", "standard", "third angle", "first angle",
    "do not scale", "proprietary", "confidential",
}

_EXCLUDE_RE = re.compile(
    r'^\s*(?:part\s*n[ou]|drawing\s*n[ou]|sheet\s*n[ou]|rev|scale|date|'
    r'qty|quantity|drawn|checked|approved|description|material|weight|'
    r'volume|tolerance|copyright|ecn|note|supplier|inspection|third|first|'
    r'do\s*not|proto|release|standard|proprietary|confidential)\b',
    re.IGNORECASE,
)

# Ignore pure date strings  DD-MM-YYYY or DD/MM/YYYY
_DATE_RE = re.compile(r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b')
# Ignore purely alphabetic long strings (part descriptions, notes)
_ALPHA_LONG_RE = re.compile(r'^[A-Za-z\s,./\-]{8,}$')
# Ignore part/drawing number codes: alphanumeric with hyphens  DG-BTG-STD-001
_PART_NUM_RE = re.compile(r'^[A-Z0-9]{2,}(?:[-_/][A-Z0-9]{1,}){2,}$')
# Ignore sheet size codes A0 A1 A2 A3 A4
_SHEET_SIZE_RE = re.compile(r'^A[0-4]$')
# Ignore weight/mass values: 0.416 kg
_WEIGHT_RE = re.compile(r'\d+\.?\d*\s*(?:kg|g\b|lbs?|oz)\b', re.IGNORECASE)
# Ignore pure text labels: 3+ words, no digits
_LABEL_LONG_RE = re.compile(r'^[A-Za-z][A-Za-z\s]{12,}$')


# ─────────────────────────────────────────────────────────────────────────────
# DIMENSION PATTERNS
# ─────────────────────────────────────────────────────────────────────────────

_DIM_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Diameter with optional hole note / TYP
    (re.compile(r'[Ø⌀ÔO]\s*(\d+\.?\d*)\s*(?:THRU\s*HOLE|thru\s*hole|TYP|typ)?', re.IGNORECASE), "diameter"),
    # Radius with TYP
    (re.compile(r'\bR\s*(\d+\.?\d*)\s*(?:TYP|typ)?\b', re.IGNORECASE), "radius"),
    # Angle with optional TYP
    (re.compile(r'\b(\d+\.?\d*)\s*°\s*(?:TYP|typ)?\b', re.IGNORECASE), "angle"),
    # Thickness
    (re.compile(r'\b(\d+\.?\d*)\s*THK\b', re.IGNORECASE), "thickness"),
    # Typical numeric
    (re.compile(r'\b(\d+\.?\d*)\s*TYP\b', re.IGNORECASE), "typical"),
    # THRU HOLE standalone
    (re.compile(r'\b(\d+\.?\d*)\s*THRU\s*HOLE\b', re.IGNORECASE), "thru_hole"),
    # Plain integer / decimal — lowest priority
    (re.compile(r'^\s*(\d+\.?\d*)\s*$'), "linear"),
]


# ─────────────────────────────────────────────────────────────────────────────
# TOLERANCE PATTERNS
# ─────────────────────────────────────────────────────────────────────────────

_TOL_PATTERNS: list[tuple[re.Pattern, str]] = [
    # ±0.2  or  ± 0.2
    (re.compile(r'[±\+/-]?\s*[±]\s*(\d+\.?\d*)'), "plus_minus"),
    # +0.2/-0.1  or  +0 / -0.2
    (re.compile(r'\+\s*(\d+\.?\d*)\s*/?\s*-\s*(\d+\.?\d*)'), "upper_lower"),
    # 84.5 +0 -0.2 (space-separated / OCR merged)
    (re.compile(r'(\d+\.?\d*)\s*\+(\d*\.?\d*)\s*-\s*(\d+\.?\d*)'), "nominal_tol"),
    # OCR stacked tolerance: "0\n-0.2" → "0 -0.2" or "0-0.2"
    (re.compile(r'^0\s*[-–]\s*(\d+\.?\d+)$'), "upper_zero_lower"),
    # Upper only  +0.2
    (re.compile(r'^\s*\+\s*(\d+\.?\d*)\s*$'), "upper_only"),
    # Lower only  -0.05  (must have decimal to avoid catching negative dims)
    (re.compile(r'^\s*-\s*(0\.\d+)\s*$'), "lower_only"),
    # General tolerance note: "X.X ±Y"  e.g. "84.7 ±0.2"
    (re.compile(r'(\d+\.?\d*)\s*[±]\s*(\d+\.?\d*)'), "nominal_pm"),
    # Nominal + upper only: "84.7+0.2"  (no minus part)
    (re.compile(r'^(\d+\.?\d*)\s*\+\s*(\d+\.?\d*)$'), "nominal_upper"),
]


# ─────────────────────────────────────────────────────────────────────────────
# GD&T / FCF PATTERNS
# ─────────────────────────────────────────────────────────────────────────────

_GDT_SYMBOLS = frozenset("⌖⏊⏥∥⌭⌒◎⊕↗○⌗—⊙⊿△▽◁▷⬡⌀⌂⊥▼")
_GDT_WORDS = frozenset({
    "position", "perpendicularity", "flatness", "parallelism",
    "straightness", "circularity", "cylindricity", "profile",
    "angularity", "runout", "concentricity", "symmetry",
    "true position", "total runout", "profile of a line", "profile of a surface",
})

# Pipe-delimited FCF frame:  |⊕|Ø0.2|A|B|C|  or  ⊕ Ø0.2 A
_FCF_PIPE_RE = re.compile(
    r'[|│\[\(]?\s*[⌖⏊⥽⏥∥⌭⌒◎⊕↗○⌗⊙⊿△▽◁▷⬡⊥]\s*[|│]',
    re.IGNORECASE
)
# Pipe frame where GD&T symbol was OCR-dropped:  |0.4|A|  or  |Ø0.4|A|
_FCF_PIPE_NO_SYM_RE = re.compile(
    r'[|│]\s*[Øø⌀]?\s*(\d+\.\d+)\s*[|│]\s*[A-Z]\b'
)
# Ø0.2 preceded by GD&T symbol context (e.g. "⊕ Ø0.2 A")
_FCF_TOL_RE = re.compile(
    r'[⌖⏊⏥∥⌭⌒◎⊕↗○⌗⊙].{0,6}[Øø⌀O]\s*(\d+\.?\d*)',
    re.IGNORECASE
)
# OCR often reads GD&T frames as text with | separators
_FCF_FULL_RE = re.compile(
    r'[|│]?\s*([⌖⏊⏥∥⌭⌒◎⊕↗○⌗⊙]|position|flatness|perpendicular|parallel'  
    r'|straightness|circularity|cylindricity|angularity|runout|concentricity|symmetry)'
    r'\s*[|│]?\s*[Øø⌀]?\s*(\d+\.?\d*)',
    re.IGNORECASE
)

_DATUM_SINGLE_RE = re.compile(r'^[A-Z]$')
_DATUM_BRACKETED_RE = re.compile(r'[\[\(<\-]([A-Z])[\]\)>\-]')
# Datum in feature control frame references: A B C at end of FCF
_DATUM_FCF_RE = re.compile(r'\b([A-Z])\s+([A-Z])\b')
# Datum triangle/flag indicator
_DATUM_FLAG_RE = re.compile(r'[▽△-]\s*([A-Z])\s*[-▽△]')


# ─────────────────────────────────────────────────────────────────────────────
# CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────

class RuleClassifier:
    """
    Classify OCR text into engineering drawing annotation categories.
    Returns a classification dict or None if the text should be ignored.
    """

    def classify(self, text: str) -> Optional[dict]:
        """
        Classify text. Returns dict with category / parsed / confidence / rule_matched,
        or None if not an engineering annotation.
        """
        raw = text.strip()
        if not raw or len(raw) < 1:
            return None

        # ── Normalise OCR artifacts before any matching ────────────────────
        t = _normalize_ocr(raw)

        # ── Exclusion checks ───────────────────────────────────────────────
        if self._is_excluded(t):
            return None

        # ── Priority order: GDT → datum → tolerance → dimension ───────────
        result = (
            self._check_gdt(t) or
            self._check_datum(t) or
            self._check_tolerance(t) or
            self._check_dimension(t)
        )

        # Only flag as needs_review when text is genuinely annotation-like
        # (contains digits + known annotation structure) but unclassified
        if result is None and self._looks_like_annotation(t):
            return {
                "category": "needs_review",
                "raw_text": raw,
                "normalized_text": t,
                "parsed": {"raw": t},
                "confidence": 0.35,
                "rule_matched": "uncertain",
            }

        return result

    # ── exclusion ─────────────────────────────────────────────────────────────

    def _is_excluded(self, text: str) -> bool:
        t = text.strip()
        t_lower = t.lower()
        for phrase in _EXCLUDE_PHRASES:
            if t_lower.startswith(phrase):
                return True
        if _EXCLUDE_RE.match(t):
            return True
        if _DATE_RE.search(t):
            return True
        if _ALPHA_LONG_RE.match(t):
            return True
        if _PART_NUM_RE.match(t):
            return True
        if _SHEET_SIZE_RE.match(t):
            return True
        if _WEIGHT_RE.search(t):
            return True
        if _LABEL_LONG_RE.match(t):
            return True
        # Exclude single characters that are not A-C datums (likely grid refs)
        if len(t) == 1 and t.isalpha() and t.upper() not in ('A', 'B', 'C', 'D', 'E'):
            return True
        # Exclude numbers > 4 digits (e.g. years, part serials)
        if re.match(r'^\d{5,}$', t):
            return True
        # Exclude list item markers: "1.", "2.", "3." — these are notes numbering
        if re.match(r'^\d{1,2}\.\s*$', t):
            return True
        # NOTE: Do NOT exclude single digits ("7", "8") globally — they are
        # valid dimensions. Border-grid digits are filtered by position
        # (border zone + single-character size) in hybrid_pipeline.
        return False

    def _looks_like_annotation(self, text: str) -> bool:
        """
        Return True only if text strongly looks like an engineering annotation
        that could not be classified.  Stricter to reduce false positives.
        """
        if not re.search(r'\d', text) or len(text) > 25:
            return False
        # Reject if it looks like a title block value (uppercase word + digits)
        if re.match(r'^[A-Z]{3,}\s*\d', text):
            return False
        # Must contain a digit adjacent to decimal, symbol, or unit keyword
        _ANN_RE = re.compile(
            r'(\d+\.\d+|[ØøÔ°±⌀▼▽Rr]\s*\d|\d\s*[°±▼▽Rr]|\d{2,}\.\d|'
            r'\b\d+\s*(?:THK|TYP|THRU)\b)'
        )
        return bool(_ANN_RE.search(text))

    # ── GD&T ──────────────────────────────────────────────────────────────────

    def _check_gdt(self, text: str) -> Optional[dict]:
        # 1. Pipe-delimited FCF frame  |⊕|Ø0.2|A|B|
        if _FCF_PIPE_RE.search(text):
            return {
                "category": "gdt_fcf",
                "raw_text": text,
                "normalized_text": text,
                "parsed": self._parse_gdt(text),
                "confidence": 0.97,
                "rule_matched": "fcf_pipe_frame",
            }
        # 1b. Pipe frame without GD&T symbol (OCR drop) — |0.4|A| or |Ø0.4|A|
        if _FCF_PIPE_NO_SYM_RE.search(text):
            return {
                "category": "gdt_fcf",
                "raw_text": text,
                "normalized_text": text,
                "parsed": self._parse_gdt(text),
                "confidence": 0.75,
                "rule_matched": "fcf_pipe_no_symbol",
            }
        # 2. Full FCF text pattern  ⊕ Ø0.2 A B C
        if _FCF_FULL_RE.search(text):
            return {
                "category": "gdt_fcf",
                "raw_text": text,
                "normalized_text": text,
                "parsed": self._parse_gdt(text),
                "confidence": 0.95,
                "rule_matched": "fcf_full_pattern",
            }
        # 3. GD&T symbol direct match
        if any(c in text for c in _GDT_SYMBOLS):
            return {
                "category": "gdt_fcf",
                "raw_text": text,
                "normalized_text": text,
                "parsed": self._parse_gdt(text),
                "confidence": 0.92,
                "rule_matched": "gdt_symbol",
            }
        # 4. GD&T keyword match
        t_lower = text.lower()
        for word in _GDT_WORDS:
            if word in t_lower:
                return {
                    "category": "gdt_fcf",
                    "raw_text": text,
                    "normalized_text": text,
                    "parsed": self._parse_gdt(text),
                    "confidence": 0.80,
                    "rule_matched": f"gdt_word:{word}",
                }
        return None

    def _parse_gdt(self, text: str) -> dict:
        parsed: dict = {"datums": []}
        # Symbol
        for sym in _GDT_SYMBOLS:
            if sym in text:
                parsed["symbol"] = sym
                break
        # Tolerance value
        m = re.search(r'(\d+\.?\d*)', text)
        if m:
            parsed["tolerance"] = m.group(1)
        # Diameter modifier
        parsed["diameter_modifier"] = any(c in text for c in ("⌀", "Ø"))
        # Datum references A B C D
        for ch in text:
            if ch.isupper() and ch.isalpha() and ch not in parsed["datums"]:
                parsed["datums"].append(ch)
        return parsed

    # ── Datum ─────────────────────────────────────────────────────────────────

    def _check_datum(self, text: str) -> Optional[dict]:
        t = text.strip()
        # Datum flag/triangle indicator  -A-  ▽A▽
        m = _DATUM_FLAG_RE.search(t)
        if m:
            return {
                "category": "datum",
                "raw_text": text,
                "normalized_text": text,
                "parsed": {"label": m.group(1)},
                "confidence": 0.97,
                "rule_matched": "datum_flag",
            }
        # Bracketed  [A] <B> (C) -A-
        m = _DATUM_BRACKETED_RE.search(t)
        if m:
            return {
                "category": "datum",
                "raw_text": text,
                "normalized_text": text,
                "parsed": {"label": m.group(1)},
                "confidence": 0.95,
                "rule_matched": "datum_bracketed",
            }
        # Single uppercase letter A / B / C — only classify if standalone
        # (not inside longer words like part numbers)
        if _DATUM_SINGLE_RE.match(t) and t.isupper():
            return {
                "category": "datum",
                "raw_text": text,
                "normalized_text": text,
                "parsed": {"label": t},
                "confidence": 0.65,
                "rule_matched": "datum_single",
            }
        return None

    # ── Tolerance ────────────────────────────────────────────────────────────

    def _check_tolerance(self, text: str) -> Optional[dict]:
        for pattern, tol_type in _TOL_PATTERNS:
            m = pattern.search(text)
            if m:
                return {
                    "category": "tolerance",
                    "raw_text": text,
                    "normalized_text": text,
                    "parsed": self._parse_tolerance(text, tol_type, m),
                    "confidence": 0.90,
                    "rule_matched": f"tol:{tol_type}",
                }
        return None

    def _parse_tolerance(self, text: str, tol_type: str, match: re.Match) -> dict:
        parsed: dict = {"type": tol_type, "unit": "mm"}
        if tol_type == "plus_minus":
            parsed["value"] = f"±{match.group(1)}"
        elif tol_type == "upper_lower":
            parsed["upper_tolerance"] = f"+{match.group(1)}"
            parsed["lower_tolerance"] = f"-{match.group(2)}"
        elif tol_type == "nominal_tol":
            parsed["nominal_value"] = match.group(1)
            parsed["upper_tolerance"] = f"+{match.group(2) or '0'}"
            parsed["lower_tolerance"] = f"-{match.group(3)}"
        elif tol_type == "upper_zero_lower":
            parsed["upper_tolerance"] = "+0"
            parsed["lower_tolerance"] = f"-{match.group(1)}"
        elif tol_type == "nominal_pm":
            parsed["nominal_value"] = match.group(1)
            parsed["value"] = f"±{match.group(2)}"
        elif tol_type in ("upper_only", "lower_only"):
            parsed["value"] = match.group(0).strip()
        elif tol_type == "nominal_upper":
            parsed["nominal_value"] = match.group(1)
            parsed["upper_tolerance"] = f"+{match.group(2)}"
            parsed["lower_tolerance"] = "+0"
        return parsed

    # ── Dimension ────────────────────────────────────────────────────────────

    def _check_dimension(self, text: str) -> Optional[dict]:
        for pattern, dim_type in _DIM_PATTERNS:
            m = pattern.search(text)
            if m:
                return {
                    "category": "dimension",
                    "raw_text": text,
                    "normalized_text": text,
                    "parsed": self._parse_dimension(text, dim_type, m),
                    "confidence": 0.85,
                    "rule_matched": f"dim:{dim_type}",
                }
        return None

    def _parse_dimension(self, text: str, dim_type: str, match: re.Match) -> dict:
        parsed: dict = {"type": dim_type, "unit": "mm"}
        try:
            parsed["value"] = match.group(1)
        except IndexError:
            parsed["value"] = text.strip()
        if re.search(r'\bTYP\b', text, re.IGNORECASE):
            parsed["typical"] = True
        if re.search(r'\bTHRU\b|\bHOLE\b', text, re.IGNORECASE):
            parsed["thru_hole"] = True
        return parsed
