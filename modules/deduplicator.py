"""
modules/deduplicator.py
IoU-based deduplication for detected engineering annotation items.
Priority: OCR exact > VLM > rule > YOLO
"""
from __future__ import annotations

import re
from typing import Any

# ─────────────────────────────────────────────────────────────────────────────
# GEOMETRY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def iou(box1: list, box2: list) -> float:
    """Intersection-over-Union of two [x0,y0,x1,y1] boxes."""
    ix0 = max(box1[0], box2[0])
    iy0 = max(box1[1], box2[1])
    ix1 = min(box1[2], box2[2])
    iy1 = min(box1[3], box2[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter == 0:
        return 0.0
    a1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    a2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def box_from_dict(bbox_dict: dict | None) -> list:
    """Convert {x0,y0,x1,y1} dict → [x0,y0,x1,y1] list."""
    if not bbox_dict:
        return [0, 0, 0, 0]
    return [
        bbox_dict.get("x0", 0),
        bbox_dict.get("y0", 0),
        bbox_dict.get("x1", 0),
        bbox_dict.get("y1", 0),
    ]


def box_area(box: list) -> float:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


# ─────────────────────────────────────────────────────────────────────────────
# TEXT SIMILARITY
# ─────────────────────────────────────────────────────────────────────────────

def text_similarity(a: str, b: str) -> float:
    """Simple text similarity 0-1 based on normalised strings."""
    a = re.sub(r'\s+', '', a.strip().lower())
    b = re.sub(r'\s+', '', b.strip().lower())
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    # Substring containment
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if shorter in longer:
        return len(shorter) / len(longer)
    # Character-set overlap (Jaccard)
    sa, sb = set(a), set(b)
    union_size = len(sa | sb)
    return len(sa & sb) / union_size if union_size else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# SOURCE PRIORITY
# ─────────────────────────────────────────────────────────────────────────────

_SOURCE_PRIORITY = {
    "ocr_exact": 5,
    "paddleocr": 4,
    "easyocr": 4,
    "ocr": 4,
    "vlm": 3,
    "rule": 2,
    "pymupdf": 2,
    "yolo": 1,
}


def _priority(item: dict) -> int:
    return _SOURCE_PRIORITY.get(item.get("_source", "rule"), 0)


# ─────────────────────────────────────────────────────────────────────────────
# DEDUPLICATION
# ─────────────────────────────────────────────────────────────────────────────

def deduplicate(
    items: list[dict],
    iou_thresh: float = 0.45,
    text_sim_thresh: float = 0.75,
) -> list[dict]:
    """
    Remove duplicate detections.
    Two items are duplicates if:
      - IoU >= iou_thresh  AND  (text_similarity >= text_sim_thresh OR same category)
    When a duplicate is found, keep the higher-priority item, merge source flags.
    """
    if not items:
        return []

    sorted_items = sorted(items, key=_priority, reverse=True)
    kept: list[dict] = []

    for candidate in sorted_items:
        c_box = box_from_dict(candidate.get("bbox_image"))
        c_text = candidate.get("normalized_text") or candidate.get("raw_text", "")
        c_cat = candidate.get("category", "")

        is_dup = False
        for kept_item in kept:
            k_box = box_from_dict(kept_item.get("bbox_image"))

            k_text = kept_item.get("normalized_text") or kept_item.get("raw_text", "")
            k_cat = kept_item.get("category", "")
            sim = text_similarity(c_text, k_text)
            cats_compatible = (
                c_cat == k_cat
                or (c_cat in ("gdt_fcf", "datum") and k_cat in ("gdt_fcf", "datum"))
            )

            # Degenerate bbox path: fall back to pure text+category dedup
            # (prevents zero-area VLM items from multiplying as separate records)
            if box_area(c_box) == 0 or box_area(k_box) == 0:
                if sim >= 0.90 and cats_compatible:
                    is_dup_text_only = True
                else:
                    continue
            else:
                overlap = iou(c_box, k_box)
                if overlap < iou_thresh:
                    continue
                is_dup_text_only = False

            if is_dup_text_only or sim >= text_sim_thresh or cats_compatible:
                is_dup = True
                # Merge source tracking
                sources = kept_item.setdefault("_merged_sources", [kept_item.get("_source")])
                sources.append(candidate.get("_source"))
                # If candidate has a richer (longer, more precise) text, use it
                if len(c_text) > len(k_text) and any(
                    sym in c_text for sym in "⌖⏊⏥∥⌭Ø⌀±"
                ):
                    kept_item["raw_text"] = candidate["raw_text"]
                    kept_item["normalized_text"] = c_text
                # Merge source flags dict
                for k, v in candidate.get("source", {}).items():
                    if v:
                        kept_item.setdefault("source", {})[k] = True
                # Upgrade category if VLM or rule identified it as GDT
                if c_cat == "gdt_fcf" and k_cat not in ("gdt_fcf",):
                    kept_item["category"] = "gdt_fcf"
                # Raise confidence if more sources agree
                kept_item["confidence"] = min(
                    1.0, kept_item.get("confidence", 0.5) + 0.05
                )
                break

        if not is_dup:
            kept.append(candidate)

    return kept


def merge_source_lists(
    ocr_items: list[dict],
    vlm_items: list[dict],
    rule_items: list[dict],
    yolo_items: list[dict] | None = None,
) -> list[dict]:
    """
    Merge items from different sources, tag each with _source, then deduplicate.
    """
    tagged: list[dict] = []

    for item in ocr_items:
        item.setdefault("_source", item.get("source", {}).get("ocr_backend", "ocr"))
        tagged.append(item)

    for item in vlm_items:
        item.setdefault("_source", "vlm")
        tagged.append(item)

    for item in rule_items:
        item.setdefault("_source", "rule")
        tagged.append(item)

    for item in (yolo_items or []):
        item.setdefault("_source", "yolo")
        tagged.append(item)

    return deduplicate(tagged)
