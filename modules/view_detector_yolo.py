"""
YOLO-based drawing view detection for multi-view engineering sheets.

Runs on the same raster as the VLM pipeline (e.g. 300 DPI) so bboxes are in
page pixel coordinates and align with grounding.

Configure:
  YOLO_VIEW_MODEL — optional absolute path; default: <project>/my_model.pt
  YOLO_VIEW_CONF  — confidence threshold (default 0.25)
  YOLO_VIEW_ENABLED — set to "0" / "false" to disable without removing weights
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from config import BASE_DIR

# ── Windows DLL pre-load ──────────────────────────────────────────────────────
# Must happen at module import time (Flask startup) so torch's shm.dll and its
# dependency chain (libuv, MSVC CRT) are resolved BEFORE PaddleOCR or OpenCV
# load their own incompatible versions — which would cause [WinError 127].
if sys.platform == "win32":
    try:
        import ctypes
        import torch as _torch
        _torch_lib = Path(_torch.__file__).parent / "lib"
        if _torch_lib.is_dir():
            os.add_dll_directory(str(_torch_lib))
            _shm = _torch_lib / "shm.dll"
            if _shm.is_file():
                ctypes.CDLL(str(_shm))
    except Exception:
        pass

try:
    from PIL import ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    ImageDraw = None  # type: ignore
    ImageFont = None  # type: ignore

_MODEL = None
_WEIGHTS_LOADED: str | None = None

PREVIEW_FILENAME = "yolo_detection_preview.png"


def default_yolo_weights() -> Path:
    env = (os.getenv("YOLO_VIEW_MODEL") or "").strip()
    if env:
        p = Path(env)
        return p if p.is_absolute() else (BASE_DIR / p)
    return BASE_DIR / "my_model.pt"


def yolo_views_enabled() -> bool:
    v = (os.getenv("YOLO_VIEW_ENABLED") or "true").strip().lower()
    return v not in ("0", "false", "no", "off")


def _area_px(b: tuple[int, int, int, int]) -> int:
    x0, y0, x1, y1 = b
    return max(0, x1 - x0) * max(0, y1 - y0)


def _intersection_area(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> int:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix0 >= ix1 or iy0 >= iy1:
        return 0
    return (ix1 - ix0) * (iy1 - iy0)


def _fraction_inside_exclude(
    bbox: tuple[int, int, int, int],
    exclude: tuple[int, int, int, int],
) -> float:
    """Fraction of bbox area overlapping exclude rectangle."""
    inter = _intersection_area(bbox, exclude)
    da = _area_px(bbox)
    return inter / da if da else 0.0


def _exclude_regions_from_layout(
    layout: dict[str, Any], img_w: int, img_h: int
) -> list[tuple[int, int, int, int]]:
    boxes: list[tuple[int, int, int, int]] = []
    for key in ("title_block", "bom", "notes", "revision_strip"):
        reg = layout.get(key)
        if reg is None:
            continue
        if not isinstance(reg, (list, tuple)) or len(reg) != 4:
            continue
        try:
            x0, y0, x1, y1 = (int(reg[0]), int(reg[1]), int(reg[2]), int(reg[3]))
        except (TypeError, ValueError):
            continue
        if x1 <= x0 or y1 <= y0:
            continue
        if x0 < 0 or y0 < 0 or x1 > img_w + 2 or y1 > img_h + 2:
            continue
        boxes.append((x0, y0, x1, y1))
    return boxes


def _should_drop_detection(
    bbox: tuple[int, int, int, int],
    excludes: list[tuple[int, int, int, int]],
    page_area: int,
    frac_max_inside_exclude: float = 0.85,  # raised from 0.60 — very forgiving for title blocks
    min_area_ratio: float = 0.001,           # lowered so small views are kept
) -> bool:
    """Drop a detection only when it is MOSTLY inside an exclude zone.

    A view that partially overlaps a title-block/BOM region (e.g. 30-40%) is a
    REAL drawing view that should be kept.  We only discard boxes when 60%+ of
    their area falls inside an excluded zone — those are almost certainly false
    positives that are really part of the title block table rows.
    """
    area = _area_px(bbox)
    if page_area <= 0 or area <= 0:
        return True
    if area < min_area_ratio * page_area:
        return True
    for ex in excludes:
        if _fraction_inside_exclude(bbox, ex) >= frac_max_inside_exclude:
            return True
    return False


def _pad_bbox(
    bbox: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.015,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    pad = int(max(4, pad_ratio * min(img_w, img_h)))
    return (
        max(0, x0 - pad),
        max(0, y0 - pad),
        min(img_w, x1 + pad),
        min(img_h, y1 + pad),
    )


def save_yolo_detection_preview(
    page_img,
    rows: list[dict[str, Any]],
    output_path: Path,
    *,
    conf_threshold: float,
    n_raw_before_filter: int,
    weights_label: str,
) -> None:
    """
    Draw YOLO boxes on a copy of the page image.

    Each row: bbox_raw (x0,y0,x1,y1), class_name, confidence, kept (bool),
    optional bbox_padded for kept boxes (what the VLM crop uses).
    Orange = raw detection but filtered out; green = kept for pipeline.
    """
    if ImageDraw is None:
        return
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = page_img.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    img_w, img_h = img.size
    try:
        font = ImageFont.truetype("arial.ttf", max(16, min(img_w, img_h) // 140))
    except OSError:
        try:
            font = ImageFont.truetype(
                "C:/Windows/Fonts/arial.ttf", max(16, min(img_w, img_h) // 140)
            )
        except OSError:
            font = ImageFont.load_default()

    n_kept = sum(1 for r in rows if r.get("kept"))
    header = (
        f"YOLO preview | weights: {Path(weights_label).name} | "
        f"conf≥{conf_threshold} | raw={n_raw_before_filter} | kept={n_kept}"
    )
    draw.rectangle([0, 0, img_w, min(52, img_h // 12)], fill=(17, 24, 39))
    draw.text((12, 8), header[:200], fill=(248, 250, 252), font=font)

    green = (34, 197, 94)
    orange = (249, 115, 22)
    for r in rows:
        kept = bool(r.get("kept"))
        br = r["bbox_raw"]
        x0, y0, x1, y1 = (int(br[0]), int(br[1]), int(br[2]), int(br[3]))
        label = f'{r.get("class_name", "?")} {float(r.get("confidence", 0)):.2f}'
        if not kept:
            draw.rectangle([x0, y0, x1, y1], outline=orange, width=3)
            draw.text(
                (x0 + 4, max(0, y0 - 22)),
                label + " [filtered]",
                fill=orange,
                font=font,
            )
        else:
            px = r.get("bbox_padded") or [x0, y0, x1, y1]
            px0, py0, px1, py1 = (int(px[0]), int(px[1]), int(px[2]), int(px[3]))
            draw.rectangle([x0, y0, x1, y1], outline=(250, 204, 21), width=2)
            draw.rectangle([px0, py0, px1, py1], outline=green, width=4)
            draw.text(
                (px0 + 4, max(52, py0 - 24)),
                label + " [used for VLM crop]",
                fill=green,
                font=font,
            )

    img.save(output_path, format="PNG", optimize=True)
    print(f"    [yolo_views] Saved detection preview → {output_path.resolve()}")


def get_yolo_model(weights: Path):
    global _MODEL, _WEIGHTS_LOADED
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "ultralytics is required for YOLO view detection. "
            "pip install ultralytics"
        ) from e

    w = str(weights.resolve())
    if _MODEL is None or _WEIGHTS_LOADED != w:
        _MODEL = YOLO(w)
        _WEIGHTS_LOADED = w
    return _MODEL


def detect_drawing_views(
    page_img,
    layout_regions: dict[str, Any],
    *,
    conf: float | None = None,
    weights: Path | None = None,
    preview_path: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Run YOLO on a PIL RGB image; return view dicts with bbox_px (x0,y0,x1,y1).

    layout_regions: output of RegionDetector.detect() — used to filter boxes
    that sit mostly inside title block / BOM / notes.

    If preview_path is set, writes a PNG (same pixel space as page_img) showing
    every raw detection: green = kept for VLM crops, orange = filtered out.
    """
    if not yolo_views_enabled():
        return []

    wpath = weights or default_yolo_weights()
    if not wpath.is_file():
        print(f"    [yolo_views] Weights not found: {wpath} — skipping view detection")
        return []

    if conf is None:
        conf = float(os.getenv("YOLO_VIEW_CONF", "0.25"))

    img_w, img_h = page_img.size
    page_area = img_w * img_h
    excludes = _exclude_regions_from_layout(layout_regions, img_w, img_h)

    try:
        model = get_yolo_model(wpath)
    except RuntimeError as e:
        print(f"    [yolo_views] {e}")
        return []

    # Predict on PIL image; boxes are in the same pixel space as input
    results = model.predict(
        source=page_img,
        conf=conf,
        verbose=False,
    )
    preview_rows: list[dict[str, Any]] = []
    out: list[dict[str, Any]] = []
    n_raw = 0

    if not results:
        print(f"    [yolo_views] predict() returned no results")
        if preview_path:
            save_yolo_detection_preview(
                page_img,
                [],
                preview_path,
                conf_threshold=conf,
                n_raw_before_filter=0,
                weights_label=str(wpath),
            )
        return []

    r0 = results[0]
    names = getattr(r0, "names", None) or getattr(model, "names", {}) or {}

    boxes = getattr(r0, "boxes", None)
    if boxes is None or len(boxes) == 0:
        print(f"    [yolo_views] 0 detections (conf≥{conf})")
        if preview_path:
            save_yolo_detection_preview(
                page_img,
                [],
                preview_path,
                conf_threshold=conf,
                n_raw_before_filter=0,
                weights_label=str(wpath),
            )
        return []

    n_raw = len(boxes)
    for i in range(n_raw):
        b = boxes[i]
        xyxy = b.xyxy[0].tolist()
        x0, y0, x1, y1 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
        bbox = (x0, y0, x1, y1)
        cls_id = int(b.cls[0]) if b.cls is not None else -1
        cn = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
        cf = float(b.conf[0]) if b.conf is not None else 0.0
        dropped = _should_drop_detection(bbox, excludes, page_area)
        padded: tuple[int, int, int, int] | None = None
        if not dropped:
            padded = _pad_bbox(bbox, img_w, img_h)
            out.append(
                {
                    "bbox_px": padded,
                    "bbox_px_raw": bbox,
                    "confidence": cf,
                    "class_id": cls_id,
                    "class_name": cn,
                }
            )
        preview_rows.append(
            {
                "bbox_raw": list(bbox),
                "bbox_padded": list(padded) if padded else None,
                "class_name": cn,
                "confidence": cf,
                "kept": not dropped,
            }
        )

    print(f"    [yolo_views] {len(out)} view box(es) kept (from {n_raw} det @ conf≥{conf})")

    if preview_path:
        save_yolo_detection_preview(
            page_img,
            preview_rows,
            preview_path,
            conf_threshold=conf,
            n_raw_before_filter=n_raw,
            weights_label=str(wpath),
        )
    return out