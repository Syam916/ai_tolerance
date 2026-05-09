"""Evaluation runner and report builder."""
from __future__ import annotations

import json
from pathlib import Path
from modules.models import get_adapter
from modules.prompts import get_prompt


def _score(parsed_json, task_key):
    if parsed_json is None:
        return "failed"
    if task_key == "title_block":
        block = parsed_json.get("title_block", parsed_json) if isinstance(parsed_json, dict) else {}
        keys = ["part_number", "drawing_number", "revision", "material", "units", "scale", "sheet_number"]
        present = sum(1 for k in keys if k in block and block[k] is not None)
        ratio = present / len(keys)
    elif task_key == "dimensions":
        dims = parsed_json.get("dimensions", [])
        ratio = min(len(dims), 10) / 10 if isinstance(dims, list) else 0
    elif task_key == "gdt_pmi":
        gdt = parsed_json.get("gdt_callouts", parsed_json.get("gdt", []))
        ratio = min(len(gdt), 5) / 5 if isinstance(gdt, list) else 0
    else:
        ratio = 0.7
    if ratio >= 0.85:
        return "good"
    if ratio >= 0.6:
        return "moderate"
    if ratio > 0:
        return "weak"
    return "failed"


class EvaluationRunner:
    def __init__(self, app_config):
        self.config = app_config

    def run_single(self, model_key, task_key, image_path, prompt_style="controlled", input_mode="full", crop_region=None, dpi=300):
        adapter = get_adapter(model_key, self.config)
        raw = adapter.infer(image_path, get_prompt(task_key, prompt_style, input_mode))
        parsed = adapter._safe_json_parse(raw.get("raw_output", ""))
        score = _score(parsed, task_key)
        return {
            "model_key": model_key,
            "task_key": task_key,
            "dpi": dpi,
            "input_mode": input_mode,
            "crop_region": crop_region,
            "prompt_style": prompt_style,
            "raw_output": raw.get("raw_output"),
            "parsed_json": json.dumps(parsed) if parsed else None,
            "extraction_score": score,
            "json_valid": parsed is not None,
            "fields_correct": 0,
            "fields_total": 0,
            "latency_ms": raw.get("latency_ms", 0),
            "failure_types": json.dumps([] if parsed is not None else ["json_invalid"]),
            "notes": raw.get("error"),
        }

    def run_session(self, session_config, image_paths, progress_callback=None):
        models = session_config.get("selected_models", [])
        tasks = session_config.get("selected_tasks", [])
        default_dpi = int(session_config.get("dpi", 300))

        # Prefer full-page renders; fall back to any available path.
        image_path = None
        for key in ("full_300", "full_600"):
            candidate = image_paths.get(key)
            if candidate and Path(candidate).exists():
                image_path = candidate
                default_dpi = int(key.split("_")[1])
                break
        if image_path is None:
            for _, candidate in image_paths.items():
                if candidate and Path(candidate).exists():
                    image_path = candidate
                    break

        if image_path is None:
            return []

        results = []
        for mk in models:
            for tk in tasks:
                # Day-1 simplified mode: one pass, full input, controlled prompt.
                results.append(
                    self.run_single(
                        mk, tk, image_path, prompt_style="controlled",
                        input_mode="full", crop_region=None, dpi=default_dpi
                    )
                )
        return results


class ReportBuilder:
    WEIGHT = {"good": 3, "moderate": 2, "weak": 1, "failed": 0}

    def build_matrix(self, results):
        matrix = {}
        totals = {}
        counts = {}
        fvc = {}
        for r in results:
            mk, tk, s = r["model_key"], r["task_key"], r["extraction_score"] or "failed"
            matrix.setdefault(mk, {})
            prev = matrix[mk].get(tk)
            if prev is None or self.WEIGHT[s] > self.WEIGHT.get(prev, 0):
                matrix[mk][tk] = s
            totals[mk] = totals.get(mk, 0) + self.WEIGHT[s]
            counts[mk] = counts.get(mk, 0) + 1
            fvc.setdefault(mk, {})
            key = "full" if r.get("input_mode") == "full" else f"crop_{r.get('crop_region')}"
            fvc[mk][key] = s
        model_totals = {k: (totals[k] / max(counts[k], 1)) for k in totals}
        ranked = sorted(model_totals, key=model_totals.get, reverse=True)
        return {"matrix": matrix, "model_totals": model_totals, "ranked_models": ranked, "full_vs_crop": fvc}

    def build_observations(self, results):
        return [
            {
                "model": r["model_key"],
                "task": r["task_key"],
                "dpi": r["dpi"],
                "mode": r["input_mode"],
                "region": r.get("crop_region"),
                "style": r["prompt_style"],
                "score": r["extraction_score"],
                "json_valid": r["json_valid"],
                "latency_ms": r["latency_ms"],
                "failures": json.loads(r.get("failure_types") or "[]"),
                "notes": r.get("notes"),
            }
            for r in results
        ]

    def build_recommendation(self, ranked_models, matrix):
        return {
            "primary_model": ranked_models[0] if ranked_models else None,
            "secondary_model": ranked_models[1] if len(ranked_models) > 1 else None,
            "risks": ["Validate with additional drawings before production."],
            "next_steps": ["Compare full-page vs crop accuracy on 3-5 drawings.", "Shortlist top 1-2 models for phase 2."],
        }

