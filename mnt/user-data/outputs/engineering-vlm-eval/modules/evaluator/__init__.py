"""
modules/evaluator/__init__.py
Core evaluation logic: run tasks, score results, classify failures.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from loguru import logger

from modules.models import get_adapter, BaseVLMAdapter
from modules.prompts import get_prompt


# ─────────────────────────────────────────────────────────────────────────────
# Failure type definitions
# ─────────────────────────────────────────────────────────────────────────────

FAILURE_TYPES = [
    "symbol_misread",         # GD&T symbol misread or substituted
    "numeric_misread",        # Wrong number extracted
    "tolerance_omitted",      # Tolerance not captured
    "field_missing",          # Expected field absent from output
    "json_invalid",           # Output is not parseable JSON
    "wrong_field_name",       # Field name not matching schema
    "hallucinated_value",     # Value not present in drawing
    "unit_wrong",             # Wrong unit (mm vs inch)
    "datum_misread",          # Wrong datum reference
    "null_not_used",          # Used "" or "N/A" instead of null
    "extra_fields",           # Unexpected fields in output
    "truncated_output",       # Output cut off mid-way
]

# ─────────────────────────────────────────────────────────────────────────────
# Scoring helpers
# ─────────────────────────────────────────────────────────────────────────────

def score_extraction(parsed_json: Optional[dict], task_key: str) -> str:
    """
    Score a parsed JSON result for a task.
    Returns: "good" | "moderate" | "weak" | "failed"
    """
    if parsed_json is None:
        return "failed"

    if task_key == "title_block":
        expected_fields = [
            "part_number", "drawing_number", "revision", "material",
            "units", "scale", "sheet_number",
        ]
        present = sum(1 for f in expected_fields if f in parsed_json)
        ratio = present / len(expected_fields)
    elif task_key == "dimensions":
        items = parsed_json.get("dimensions", [])
        if len(items) == 0:
            return "failed"
        has_tolerance = sum(1 for d in items if d.get("tolerance") is not None)
        has_nominal = sum(1 for d in items if d.get("nominal_value") is not None)
        ratio = (len(items) / 10 + has_tolerance / max(len(items), 1) + has_nominal / max(len(items), 1)) / 3
    elif task_key == "gdt_pmi":
        items = parsed_json.get("gdt_callouts", [])
        if len(items) == 0:
            return "failed"
        has_symbol = sum(1 for d in items if d.get("symbol") is not None)
        ratio = has_symbol / len(items)
    elif task_key == "output_reliability":
        tb = parsed_json.get("title_block", {})
        expected = ["part_number", "drawing_number", "revision", "material", "units", "scale"]
        present = sum(1 for f in expected if f in tb)
        ratio = present / len(expected)
    else:
        ratio = 0.5

    if ratio >= 0.85:
        return "good"
    elif ratio >= 0.60:
        return "moderate"
    elif ratio > 0.0:
        return "weak"
    return "failed"


def detect_failures(raw_output: str, parsed_json: Optional[dict]) -> list[str]:
    """Detect and classify failure types from raw output and parsed JSON."""
    failures = []

    if not raw_output or raw_output.strip() == "":
        failures.append("truncated_output")
        return failures

    if parsed_json is None:
        failures.append("json_invalid")

    if parsed_json is not None:
        raw_lower = raw_output.lower()
        # Check for null substitutes
        if '"n/a"' in raw_lower or '"unknown"' in raw_lower or '""' in raw_output:
            failures.append("null_not_used")
        # Check for numeric values stored as strings
        def _check_str_numbers(obj, path=""):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    _check_str_numbers(v, f"{path}.{k}")
            elif isinstance(obj, list):
                for i, v in enumerate(obj):
                    _check_str_numbers(v, f"{path}[{i}]")
            elif isinstance(obj, str):
                try:
                    float(obj)
                    failures.append("numeric_misread")
                except (ValueError, TypeError):
                    pass
        _check_str_numbers(parsed_json)

    return list(set(failures))


def count_fields(parsed_json: Optional[dict], task_key: str) -> tuple[int, int]:
    """Return (correct_count, total_count) based on non-null fields."""
    if parsed_json is None:
        return 0, 0

    if task_key == "title_block":
        fields = ["part_number", "drawing_number", "revision", "material", "units", "scale", "sheet_number"]
        present = sum(1 for f in fields if parsed_json.get(f) is not None)
        return present, len(fields)
    elif task_key == "dimensions":
        items = parsed_json.get("dimensions", [])
        total = len(items) * 3  # nominal_value, tolerance, unit each count
        correct = sum(
            (1 if d.get("nominal_value") is not None else 0) +
            (1 if d.get("tolerance") is not None else 0) +
            (1 if d.get("unit") is not None else 0)
            for d in items
        )
        return correct, max(total, 1)
    elif task_key == "gdt_pmi":
        items = parsed_json.get("gdt_callouts", [])
        total = len(items) * 2  # symbol + datum_references
        correct = sum(
            (1 if d.get("symbol") is not None else 0) +
            (1 if d.get("datum_references") is not None else 0)
            for d in items
        )
        return correct, max(total, 1)
    return 0, 0


# ─────────────────────────────────────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────────────────────────────────────

class EvaluationRunner:
    """Orchestrates a full evaluation session."""

    def __init__(self, app_config: dict):
        self.config = app_config

    def run_single(
        self,
        model_key: str,
        task_key: str,
        image_path: str | Path,
        prompt_style: str = "controlled",
        input_mode: str = "full",
        crop_region: Optional[str] = None,
        dpi: int = 300,
    ) -> dict:
        """
        Run one inference and return a scored result dict.

        Returns:
            {
                model_key, task_key, dpi, input_mode, crop_region, prompt_style,
                raw_output, parsed_json, extraction_score, json_valid,
                fields_correct, fields_total, latency_ms, failure_types, notes
            }
        """
        adapter: BaseVLMAdapter = get_adapter(model_key, self.config)
        prompt = get_prompt(task_key, prompt_style, input_mode)

        logger.info(f"Running {model_key} / {task_key} / {prompt_style} / {input_mode} @ {dpi}dpi")

        infer_result = adapter.infer(image_path, prompt)

        raw_output = infer_result.get("raw_output", "")
        latency_ms = infer_result.get("latency_ms", 0)
        error = infer_result.get("error")

        # Parse JSON
        parsed_json = None
        json_valid = False
        if raw_output:
            parsed_json = adapter._safe_json_parse(raw_output)
            json_valid = parsed_json is not None

        # Score
        extraction_score = score_extraction(parsed_json, task_key)
        failures = detect_failures(raw_output, parsed_json)
        fields_correct, fields_total = count_fields(parsed_json, task_key)

        return {
            "model_key": model_key,
            "task_key": task_key,
            "dpi": dpi,
            "input_mode": input_mode,
            "crop_region": crop_region,
            "prompt_style": prompt_style,
            "raw_output": raw_output,
            "parsed_json": json.dumps(parsed_json) if parsed_json else None,
            "extraction_score": extraction_score,
            "json_valid": json_valid,
            "fields_correct": fields_correct,
            "fields_total": fields_total,
            "latency_ms": latency_ms,
            "failure_types": json.dumps(failures),
            "notes": f"Error: {error}" if error else None,
        }

    def run_session(
        self,
        session_config: dict,
        image_paths: dict,       # {"full_300": path, "full_600": path, "title_block_300": path, ...}
        progress_callback=None,  # callable(current, total, message)
    ) -> list[dict]:
        """
        Run a full session across all selected models × tasks × modes.
        Returns list of result dicts.
        """
        models = session_config.get("selected_models", [])
        tasks = session_config.get("selected_tasks", [])
        dpi_modes = session_config.get("dpi_modes", "300")
        input_modes = session_config.get("input_modes", "both")
        prompt_styles = ["basic", "controlled"]

        dpis = [300, 600] if dpi_modes == "both" else [int(dpi_modes)]
        modes = ["full", "crop"] if input_modes == "both" else [input_modes]

        crop_regions = ["title_block", "dimension_cluster", "gdt_region"]

        total_runs = (
            len(models) * len(tasks) * len(dpis) * len(prompt_styles) *
            (1 + len(crop_regions) if "crop" in modes else 1)
        )
        current = 0
        results = []

        for model_key in models:
            for task_key in tasks:
                for dpi in dpis:
                    for style in prompt_styles:
                        if "full" in modes:
                            key = f"full_{dpi}"
                            img_path = image_paths.get(key)
                            if img_path and Path(img_path).exists():
                                current += 1
                                if progress_callback:
                                    progress_callback(current, total_runs,
                                                      f"{model_key} / {task_key} / full / {dpi}dpi / {style}")
                                result = self.run_single(
                                    model_key, task_key, img_path,
                                    style, "full", None, dpi
                                )
                                results.append(result)

                        if "crop" in modes:
                            for region in crop_regions:
                                key = f"{region}_{dpi}"
                                img_path = image_paths.get(key)
                                if img_path and Path(img_path).exists():
                                    current += 1
                                    if progress_callback:
                                        progress_callback(current, total_runs,
                                                          f"{model_key} / {task_key} / {region} / {dpi}dpi / {style}")
                                    result = self.run_single(
                                        model_key, task_key, img_path,
                                        style, "crop", region, dpi
                                    )
                                    results.append(result)

        return results


# ─────────────────────────────────────────────────────────────────────────────
# Report builder
# ─────────────────────────────────────────────────────────────────────────────

class ReportBuilder:
    """Build comparison matrices and summaries from eval results."""

    SCORE_WEIGHT = {"good": 3, "moderate": 2, "weak": 1, "failed": 0}

    def build_matrix(self, results: list[dict]) -> dict:
        """
        Build a model × task comparison matrix.

        Returns:
            {
                "matrix": {model_key: {task_key: score_label}},
                "model_totals": {model_key: float},
                "ranked_models": [model_key, ...],
                "full_vs_crop": {model_key: {region: score_label}},
            }
        """
        matrix = {}
        model_scores = {}

        for r in results:
            mk = r["model_key"]
            tk = r["task_key"]
            score = r["extraction_score"] or "failed"

            if mk not in matrix:
                matrix[mk] = {}
                model_scores[mk] = []

            if tk not in matrix[mk]:
                matrix[mk][tk] = score
            else:
                # Best score across runs
                existing_w = self.SCORE_WEIGHT.get(matrix[mk][tk], 0)
                new_w = self.SCORE_WEIGHT.get(score, 0)
                if new_w > existing_w:
                    matrix[mk][tk] = score

            model_scores[mk].append(self.SCORE_WEIGHT.get(score, 0))

        model_totals = {mk: sum(s) / max(len(s), 1) for mk, s in model_scores.items()}
        ranked = sorted(model_totals, key=model_totals.get, reverse=True)

        # Full vs crop comparison
        full_vs_crop = {}
        for r in results:
            mk = r["model_key"]
            mode = r.get("input_mode", "full")
            region = r.get("crop_region") or "full"
            score = r["extraction_score"] or "failed"

            if mk not in full_vs_crop:
                full_vs_crop[mk] = {}
            key = f"{mode}_{region}" if mode == "crop" else "full"
            full_vs_crop[mk][key] = score

        return {
            "matrix": matrix,
            "model_totals": model_totals,
            "ranked_models": ranked,
            "full_vs_crop": full_vs_crop,
        }

    def build_observations(self, results: list[dict]) -> list[dict]:
        """Return per-result observation rows for the detail table."""
        rows = []
        for r in results:
            failures = json.loads(r.get("failure_types") or "[]")
            rows.append({
                "model": r["model_key"],
                "task": r["task_key"],
                "dpi": r["dpi"],
                "mode": r["input_mode"],
                "region": r.get("crop_region"),
                "style": r["prompt_style"],
                "score": r["extraction_score"],
                "json_valid": r["json_valid"],
                "fields_correct": r["fields_correct"],
                "fields_total": r["fields_total"],
                "latency_ms": r["latency_ms"],
                "failures": failures,
                "notes": r.get("notes"),
            })
        return rows

    def build_recommendation(self, ranked_models: list[str], matrix: dict) -> dict:
        """Generate Day 1 recommendation summary."""
        if not ranked_models:
            return {"primary": None, "secondary": None, "notes": "No results yet."}

        primary = ranked_models[0] if ranked_models else None
        secondary = ranked_models[1] if len(ranked_models) > 1 else None

        risks = []
        if primary:
            task_scores = matrix.get(primary, {})
            if task_scores.get("gdt_pmi") in ("weak", "failed"):
                risks.append("GD&T extraction is weak for top model — consider cropped input.")
            if task_scores.get("dimensions") in ("weak", "failed"):
                risks.append("Dimension extraction needs improvement.")

        return {
            "primary_model": primary,
            "secondary_model": secondary,
            "risks": risks,
            "next_steps": [
                "Run on 2–3 more drawing samples to confirm ranking.",
                "Implement cropped-region pre-processing if full-page scores are weak.",
                "Fine-tune prompts for the top model before production deployment.",
            ],
        }
