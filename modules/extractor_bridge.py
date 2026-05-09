"""
Bridge Flask sessions to gemma_model / phi_3.5 / nvidia_testing extractors.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Callable

from config import BASE_DIR
from modules.task_json_merge import combine_dpi_task_jsons

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

MODEL_LOADERS: dict[str, str] = {
    "gemma3_vision": "gemma_model",
    "phi35_vision": "phi_3.5",
    "nvidia_llama90b_vision": "nvidia_testing",
}


def _load_phi35():
    path = BASE_DIR / "phi_3.5.py"
    spec = importlib.util.spec_from_file_location("phi35_extractor", path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load phi_3.5.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["phi35_extractor"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_extractor_module(model_key: str):
    if model_key not in MODEL_LOADERS:
        raise ValueError(f"Unknown model_key: {model_key}")
    name = MODEL_LOADERS[model_key]
    if model_key == "phi35_vision":
        return _load_phi35()
    import importlib

    return importlib.import_module(name)


def _task_status(task_key: str, data: Any) -> str:
    if isinstance(data, dict) and "error" in data and len(data) <= 3:
        return "Failed"
    if not isinstance(data, dict):
        return "OK"
    if task_key == "output_reliability":
        score = data.get("json_reliability_score", "")
        if isinstance(score, str) and score.lower().startswith("weak"):
            return "Weak"
        return "OK"
    cp = data.get("controlled_prompt")
    if isinstance(cp, dict):
        if cp.get("json_valid") is True:
            return "OK"
        if cp.get("json_valid") is False:
            return "Failed"
    return "OK"


def run_model_extraction(
    *,
    model_key: str,
    model_label: str,
    pdf_path: str,
    drawing_stem: str,
    session_id: int,
    dpi: int,
    output_root: Path,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    yolo_flow: bool = False,
) -> dict[str, Any]:
    """
    Run one model pipeline at a single DPI (default 300), page 0 only.
    Returns metadata including combined JSON for that model.
    """
    mod = load_extractor_module(model_key)
    crop_regions = mod.CROP_PRESETS[mod.DEFAULT_CROP_PRESET]
    safe_id = f"s{session_id}_{drawing_stem}"
    out_paths = mod.make_output_dirs(safe_id, [dpi], output_root=output_root)
    dpi_dir = out_paths[f"dpi_{dpi}"]

    def _cb(evt: dict[str, Any]) -> None:
        if not progress_callback:
            return
        data = evt.get("data")
        if (
            evt.get("task_key") in ("_annotations", "_annotations_baseline")
            and isinstance(data, dict)
            and isinstance(data.get("annotation_images"), list)
        ):
            converted: list[dict[str, Any]] = []
            for it in data.get("annotation_images", []):
                if not isinstance(it, dict):
                    continue
                p = it.get("path")
                if not p:
                    continue
                try:
                    rel = Path(p).resolve().relative_to(output_root.resolve()).as_posix()
                except Exception:
                    continue
                converted.append(
                    {
                        "name": it.get("name") or it.get("section") or "annotated",
                        "section": it.get("section") or "all",
                        "relative_path": rel,
                        "url": f"/api/sessions/{session_id}/artifacts/{rel}",
                    }
                )
            data["annotation_images"] = converted

            # UI expects `data.annotations` (used by annotation_overlay.js).
            # Our extractors often provide `annotation_results.manifest.all_detections`
            # with pixel bboxes; convert those to normalized (x,y,w,h).
            ann_res = data.get("annotation_results")
            if isinstance(ann_res, dict):
                manifest = ann_res.get("manifest") if isinstance(ann_res.get("manifest"), dict) else {}
                img_size = manifest.get("image_size") or ann_res.get("image_size")
                if (
                    isinstance(img_size, list)
                    and len(img_size) == 2
                    and all(isinstance(x, (int, float)) for x in img_size)
                    and img_size[0] > 0
                    and img_size[1] > 0
                ):
                    img_w, img_h = float(img_size[0]), float(img_size[1])

                    def _hex_to_rgba(hex_color: str, alpha: float = 0.15) -> str | None:
                        if not isinstance(hex_color, str):
                            return None
                        c = hex_color.strip().lower()
                        if not c.startswith("#") or len(c) not in (4, 7):
                            return None
                        # Expand #rgb → #rrggbb
                        if len(c) == 4:
                            r = int(c[1] * 2, 16)
                            g = int(c[2] * 2, 16)
                            b = int(c[3] * 2, 16)
                        else:
                            r = int(c[1:3], 16)
                            g = int(c[3:5], 16)
                            b = int(c[5:7], 16)
                        return f"rgba({r},{g},{b},{alpha})"

                    # Must match SECTION_META keys in static/js/annotation_overlay.js
                    color_map = {
                        "title_block": "#3b82f6",
                        "dimensions": "#22c55e",
                        "gdt_pmi": "#f97316",
                        "bom": "#a855f7",
                        "notes": "#0ea5e9",
                        "full_vs_crop": "#64748b",
                        "output_reliability": "#94a3b8",
                    }

                    all_dets = manifest.get("all_detections") or []
                    if isinstance(all_dets, list):
                        annotations: list[dict[str, Any]] = []
                        for det in all_dets:
                            if not isinstance(det, dict):
                                continue
                            bbox_px = det.get("bbox_px")
                            if not (isinstance(bbox_px, list) and len(bbox_px) == 4):
                                continue
                            x0, y0, x1, y1 = bbox_px
                            if not all(isinstance(x, (int, float)) for x in (x0, y0, x1, y1)):
                                continue

                            section = det.get("category")
                            if section == "gdt":
                                section = "gdt_pmi"

                            # Normalize to 0-1 (UI multiplies by canvas width/height)
                            nx = max(0.0, float(x0) / img_w)
                            ny = max(0.0, float(y0) / img_h)
                            nw = max(0.0, (float(x1) - float(x0)) / img_w)
                            nh = max(0.0, (float(y1) - float(y0)) / img_h)

                            hex_color = color_map.get(section)
                            color = None
                            if hex_color:
                                color = {
                                    "stroke": hex_color,
                                    "fill": _hex_to_rgba(hex_color, alpha=0.15),
                                }

                            annotations.append(
                                {
                                    "section": section,
                                    "field": det.get("field"),
                                    "value": det.get("value"),
                                    "bbox": {"x": nx, "y": ny, "w": nw, "h": nh},
                                    "color": color,
                                }
                            )
                        data["annotations"] = annotations

        payload = {
            "type": "task",
            "model_key": model_key,
            "model_label": model_label,
            "task_file": evt.get("task_file"),
            "task_key": evt.get("task_key"),
            "status": _task_status(evt.get("task_key", ""), evt.get("data")),
            "data": data,
        }
        progress_callback(payload)

    pp_kwargs: dict[str, Any] = {}
    if "yolo_flow" in inspect.signature(mod.process_page).parameters:
        pp_kwargs["yolo_flow"] = yolo_flow

    mod.process_page(
        pdf_path=pdf_path,
        page_index=0,
        dpi=dpi,
        crop_regions=crop_regions,
        stability_runs=1,
        out_dir=dpi_dir,
        progress_callback=_cb,
        **pp_kwargs,
    )

    combined = combine_dpi_task_jsons(dpi_dir, dpi, safe_id)
    combined_path = dpi_dir / f"dpi_{dpi}_all.json"

    # Optional model-specific summary (nvidia/gemma/phi all define build_summary)
    all_results = [
        {
            "dpi": dpi,
            "tasks": combined.get("tasks", {}),
        }
    ]
    try:
        mod.build_summary(safe_id, all_results, out_paths["base"])
    except Exception:
        pass

    return {
        "model_key": model_key,
        "model_label": model_label,
        "output_base": str(out_paths["base"].resolve()),
        "dpi_combined": combined,
        "dpi_combined_path": str(combined_path.resolve()),
    }
