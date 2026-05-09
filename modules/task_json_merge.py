"""Merge per-task JSON files from a DPI folder (shared by all extractors)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


TASK_NAMES = [
    "task1_title_block",
    "task2_dimensions",
    "task3_gdt",
    "task4_fullpage_vs_crop",
    "task5_reliability",
    "task6_bom",
    "task7_notes",
]


def combine_dpi_task_jsons(dpi_dir: Path, dpi: int, drawing_id: str) -> dict[str, Any]:
    """Merge task1..task7 JSONs; save dpi_{dpi}_all.json in dpi_dir."""
    combined: dict[str, Any] = {
        "drawing_id": drawing_id,
        "dpi": dpi,
        "source_folder": str(dpi_dir),
        "tasks": {},
    }
    for tn in TASK_NAMES:
        fp = dpi_dir / f"{tn}.json"
        if fp.exists():
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    combined["tasks"][tn] = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                combined["tasks"][tn] = {"error": str(e), "file": str(fp)}
    out_path = dpi_dir / f"dpi_{dpi}_all.json"
    dpi_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    return combined


def merge_session_models(
    model_results: list[dict[str, Any]],
    session_id: int,
    dpi: int,
) -> dict[str, Any]:
    """Combine per-model dpi_all payloads into one session document."""
    out: dict[str, Any] = {
        "session_id": session_id,
        "dpi": dpi,
        "models": {},
    }
    for block in model_results:
        mk = block.get("model_key")
        if mk:
            out["models"][mk] = {
                "model_label": block.get("model_label"),
                "output_base": block.get("output_base"),
                f"dpi_{dpi}": block.get("dpi_combined"),
            }
    return out
