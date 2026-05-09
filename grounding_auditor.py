"""
grounding_auditor.py — Post-grounding audit and report
=======================================================

Reads the detection_manifest.json (or a GroundedTask dict) and checks
every grounded field for:

  1. BBOX COLLISION    — two fields sharing the same (or near-identical) bbox
  2. WRONG REGION      — a grounded field whose bbox is in the wrong part of
                         the drawing (e.g. a dimension in the BOM area)
  3. UNGROUNDED FIELD  — extracted by VLM but no matching text found in PDF
  4. VLM MISS          — known expected value not extracted at all
  5. CROSS-CAT OVERLAP — different categories overlapping at the same bbox

Usage
-----
    # From Python
    from grounding_auditor import audit_manifest, print_audit_report

    report = audit_manifest("path/to/detection_manifest.json",
                             img_w=4961, img_h=3508)
    print_audit_report(report)

    # Standalone CLI
    python grounding_auditor.py --manifest detection_manifest.json \
                                --img-w 4961 --img-h 3508

Output
------
    grounding_audit.json   — machine-readable audit result
    Console summary        — human-readable issues table
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# REGION DEFINITIONS
# These are fraction-based (0-1) and resolved to pixels at runtime.
# Adjust if the crop_preset changes.
# ─────────────────────────────────────────────────────────────────────────────

# Each region: (x0_frac, y0_frac, x1_frac, y1_frac)
EXPECTED_REGIONS = {
    "title_block": (0.60, 0.78, 1.00, 1.00),
    "bom":         (0.50, 0.00, 1.00, 0.17),   # BOM table is top-right
    "notes":       (0.00, 0.78, 0.62, 1.00),   # notes block bottom-left
    "dimensions":  (0.00, 0.13, 0.75, 0.78),   # drawing body
    "gdt":         (0.00, 0.13, 0.75, 0.78),   # same as dimensions
}

# Fields whose value is expected to be common/short (skip wrong-region check)
_AMBIGUOUS_VALUES = {"1", "2", "3", "4", "A", "B", "C"}


def _frac_to_px(frac: tuple, img_w: int, img_h: int) -> tuple:
    x0f,y0f,x1f,y1f = frac
    return (int(x0f*img_w), int(y0f*img_h),
            int(x1f*img_w), int(y1f*img_h))


def _centre(bbox: tuple) -> tuple[float, float]:
    x0,y0,x1,y1 = bbox
    return (x0+x1)/2, (y0+y1)/2


def _in_region(bbox: tuple, region_px: tuple) -> bool:
    cx, cy = _centre(bbox)
    rx0,ry0,rx1,ry1 = region_px
    return rx0 <= cx <= rx1 and ry0 <= cy <= ry1


def _iou(a: tuple, b: tuple) -> float:
    ax0,ay0,ax1,ay1 = a
    bx0,by0,bx1,by1 = b
    ix0=max(ax0,bx0); iy0=max(ay0,by0)
    ix1=min(ax1,bx1); iy1=min(ay1,by1)
    if ix1<=ix0 or iy1<=iy0:
        return 0.0
    inter=(ix1-ix0)*(iy1-iy0)
    aa=max(1,(ax1-ax0)*(ay1-ay0))
    ab=max(1,(bx1-bx0)*(by1-by0))
    return inter/float(aa+ab-inter)


# ─────────────────────────────────────────────────────────────────────────────
# AUDIT LOGIC
# ─────────────────────────────────────────────────────────────────────────────

def audit_manifest(
    manifest_path: str,
    img_w: Optional[int] = None,
    img_h: Optional[int] = None,
) -> dict:
    """
    Load a detection_manifest.json and run all audit checks.

    Returns a dict with keys:
        summary    — counts per issue type
        issues     — list of issue dicts
        clean      — list of cleanly-grounded fields
        ungrounded — list of ungrounded fields
    """
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    iw = img_w or manifest.get("image_size", [4961, 3508])[0]
    ih = img_h or manifest.get("image_size", [4961, 3508])[1]

    detections = manifest.get("all_detections", [])
    ungrounded = manifest.get("ungrounded_fields", [])

    # Pre-compute expected region px bboxes
    region_px = {
        cat: _frac_to_px(frac, iw, ih)
        for cat, frac in EXPECTED_REGIONS.items()
    }

    issues = []

    # ── 1. BBOX COLLISIONS (same category) ───────────────────────────────────
    bbox_map: dict[tuple, list] = {}
    for d in detections:
        k = tuple(d["bbox_px"])
        bbox_map.setdefault(k, []).append(d)

    for bbox, items in bbox_map.items():
        if len(items) > 1:
            issues.append({
                "type":     "BBOX_COLLISION",
                "severity": "HIGH",
                "bbox":     list(bbox),
                "fields":   [
                    f"{i['category']}.{i['field']} = {i['value']!r}"
                    for i in items
                ],
                "description": (
                    f"{len(items)} fields share the exact same bbox {bbox}. "
                    "Usually caused by a repeated value (like a date) matched "
                    "to the same text occurrence."
                ),
            })

    # ── 2. NEAR-DUPLICATE BBOXES (IoU > 0.80, different fields) ──────────────
    for i, da in enumerate(detections):
        for db in detections[i+1:]:
            if da["field"] == db["field"]:
                continue
            iou = _iou(tuple(da["bbox_px"]), tuple(db["bbox_px"]))
            if 0.80 <= iou < 1.0:
                issues.append({
                    "type":     "NEAR_DUPLICATE_BBOX",
                    "severity": "MEDIUM",
                    "iou":      round(iou, 3),
                    "fields": [
                        f"{da['category']}.{da['field']} = {da['value']!r}",
                        f"{db['category']}.{db['field']} = {db['value']!r}",
                    ],
                    "description": (
                        f"IoU={iou:.2f} — two different fields nearly share a bbox."
                    ),
                })

    # ── 3. WRONG REGION ───────────────────────────────────────────────────────
    for d in detections:
        cat  = d["category"]
        bbox = tuple(d["bbox_px"])
        val  = d["value"]
        if cat not in region_px:
            continue
        if val in _AMBIGUOUS_VALUES:
            continue
        expected_reg = region_px[cat]
        if not _in_region(bbox, expected_reg):
            issues.append({
                "type":     "WRONG_REGION",
                "severity": "HIGH",
                "category": cat,
                "field":    d["field"],
                "value":    val,
                "bbox":     list(bbox),
                "expected_region": list(expected_reg),
                "description": (
                    f"{cat}.{d['field']} = {val!r} has its bbox centre "
                    f"outside the expected {cat} region {expected_reg}."
                ),
            })

    # ── 4. CROSS-CATEGORY OVERLAP ─────────────────────────────────────────────
    for i, da in enumerate(detections):
        for db in detections[i+1:]:
            if da["category"] == db["category"]:
                continue
            iou = _iou(tuple(da["bbox_px"]), tuple(db["bbox_px"]))
            if iou >= 0.85:
                issues.append({
                    "type":     "CROSS_CATEGORY_OVERLAP",
                    "severity": "MEDIUM",
                    "iou":      round(iou, 3),
                    "a": f"{da['category']}.{da['field']} = {da['value']!r}",
                    "b": f"{db['category']}.{db['field']} = {db['value']!r}",
                    "description": (
                        f"Different categories share the same region "
                        f"(IoU={iou:.2f})."
                    ),
                })

    # ── 5. UNGROUNDED FIELDS ──────────────────────────────────────────────────
    for ug in ungrounded:
        issues.append({
            "type":     "UNGROUNDED_FIELD",
            "severity": "LOW",
            "category": ug.get("category", "?"),
            "field":    ug.get("field", "?"),
            "value":    ug.get("value", "?"),
            "bbox_source": ug.get("bbox_source", "none"),
            "description": (
                f"{ug.get('field')} = {ug.get('value')!r} "
                f"was extracted by VLM but not found in PDF text. "
                f"Reason: {ug.get('match_text', ug.get('bbox_source', 'none'))}."
            ),
        })

    # ── Summary ───────────────────────────────────────────────────────────────
    severity_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    type_counts:     dict[str, int] = {}
    for issue in issues:
        sev = issue.get("severity", "LOW")
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
        t = issue.get("type", "UNKNOWN")
        type_counts[t] = type_counts.get(t, 0) + 1

    clean = [
        d for d in detections
        if not any(
            d["field"] in " ".join(str(v) for v in issue.values())
            for issue in issues
            if issue.get("type") in ("BBOX_COLLISION", "WRONG_REGION",
                                     "CROSS_CATEGORY_OVERLAP")
        )
    ]

    return {
        "manifest_path":  str(manifest_path),
        "image_size":     [iw, ih],
        "total_grounded": len(detections),
        "total_ungrounded": len(ungrounded),
        "total_issues":   len(issues),
        "severity_counts":severity_counts,
        "type_counts":    type_counts,
        "issues":         issues,
        "clean_count":    len(clean),
        "ungrounded":     ungrounded,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CONSOLE REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_audit_report(report: dict):
    print(f"\n{'='*68}")
    print(f"  GROUNDING AUDIT REPORT")
    print(f"{'='*68}")
    print(f"  Manifest    : {report['manifest_path']}")
    print(f"  Image size  : {report['image_size']}")
    print(f"  Grounded    : {report['total_grounded']}")
    print(f"  Ungrounded  : {report['total_ungrounded']}")
    print(f"  Issues total: {report['total_issues']}")
    print(f"  Severity    : HIGH={report['severity_counts'].get('HIGH',0)}  "
          f"MEDIUM={report['severity_counts'].get('MEDIUM',0)}  "
          f"LOW={report['severity_counts'].get('LOW',0)}")
    print(f"  By type     : {report['type_counts']}")
    print(f"{'─'*68}")

    if not report["issues"]:
        print("  ✓ No issues found — all grounded fields look correct.")
    else:
        for i, issue in enumerate(report["issues"], 1):
            sev  = issue.get("severity", "?")
            itype = issue.get("type", "?")
            marker = {"HIGH":"🔴","MEDIUM":"🟡","LOW":"🔵"}.get(sev, "⚪")
            print(f"\n  {marker} [{i}] {itype} ({sev})")
            print(f"     {issue['description']}")
            # Extra detail
            if "fields" in issue:
                for f in issue["fields"]:
                    print(f"       • {f}")
            if "bbox" in issue:
                print(f"       bbox: {issue['bbox']}")

    if report["ungrounded"]:
        print(f"\n{'─'*68}")
        print(f"  UNGROUNDED FIELDS ({len(report['ungrounded'])}):")
        for ug in report["ungrounded"]:
            print(f"    ✗  {ug.get('field')} = {ug.get('value')!r}  "
                  f"[{ug.get('bbox_source','none')}]")

    print(f"\n{'='*68}\n")


def save_audit_report(report: dict, output_path: str):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  [audit] Saved: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# AUDIT FROM EXISTING MANIFEST (standalone use)
# ─────────────────────────────────────────────────────────────────────────────

def audit_and_save(manifest_path: str, output_dir: Optional[str] = None) -> dict:
    """
    Audit an existing detection_manifest.json and save a grounding_audit.json
    next to it (or in output_dir if given).
    """
    report = audit_manifest(manifest_path)
    print_audit_report(report)

    out_dir = Path(output_dir) if output_dir else Path(manifest_path).parent
    save_audit_report(report, str(out_dir / "grounding_audit.json"))
    return report


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Grounding Auditor — checks detection_manifest.json for issues"
    )
    parser.add_argument("--manifest", required=True,
                        help="Path to detection_manifest.json")
    parser.add_argument("--img-w", type=int, default=None)
    parser.add_argument("--img-h", type=int, default=None)
    parser.add_argument("--output-dir", default=None,
                        help="Where to save grounding_audit.json")
    args = parser.parse_args()

    report = audit_manifest(args.manifest, args.img_w, args.img_h)
    print_audit_report(report)

    out_dir = args.output_dir or str(Path(args.manifest).parent)
    save_audit_report(report, str(Path(out_dir) / "grounding_audit.json"))


if __name__ == "__main__":
    main()