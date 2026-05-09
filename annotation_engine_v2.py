"""
annotation_engine_v2.py  v3
============================
FIXES vs v2
-----------
FIX 1  Suppressed duplicate boxes (grounded=False + collision=True) are
       completely skipped — not drawn at all. Previously they were still
       drawn because the render loop checked grounded but the suppress step
       was only setting collision=True, not clearing bbox_px.
       Now: skip any field where grounded=False (bbox_px is None).

FIX 2  Image contrast guard — if base page image is unusually dark
       (mean pixel < 50), the annotator applies a contrast enhancement
       before drawing boxes so annotations are visible.
       This prevents the all-black annotated image from previous runs.

FIX 3  Box minimum size increased from 6px to 12px so tiny boxes on
       small-scale drawings don't disappear.

FIX 4  Label truncation increased to 32 chars for better readability.

FIX 5  Legend now shows actual detection counts per category.
"""

from __future__ import annotations
import json
import os
import re
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance

from grounding_engine import GroundedField, GroundedTask


CATEGORY_STYLES = {
    "title_block":    {"box":(59,130,246),  "fill":(59,130,246,40),
                       "label_bg":(59,130,246,220), "label_text":(255,255,255),
                       "display":"Title Block"},
    "dimensions":     {"box":(239,68,68),   "fill":(239,68,68,40),
                       "label_bg":(239,68,68,220),  "label_text":(255,255,255),
                       "display":"Dimensions"},
    "gdt":            {"box":(249,115,22),  "fill":(249,115,22,40),
                       "label_bg":(249,115,22,220), "label_text":(255,255,255),
                       "display":"GD&T / PMI"},
    "bom":            {"box":(168,85,247),  "fill":(168,85,247,40),
                       "label_bg":(168,85,247,220), "label_text":(255,255,255),
                       "display":"BOM"},
    "notes":          {"box":(14,165,233),  "fill":(14,165,233,40),
                       "label_bg":(14,165,233,220), "label_text":(255,255,255),
                       "display":"Notes"},
    "surface_finish": {"box":(34,197,94),   "fill":(34,197,94,40),
                       "label_bg":(34,197,94,220),  "label_text":(255,255,255),
                       "display":"Surface Finish"},
    "weld_symbols":   {"box":(234,179,8),   "fill":(234,179,8,40),
                       "label_bg":(234,179,8,220),  "label_text":(0,0,0),
                       "display":"Weld Symbols"},
}
_DEFAULT_STYLE = {
    "box":(100,116,139),"fill":(100,116,139,30),
    "label_bg":(100,116,139,200),"label_text":(255,255,255),"display":"Other",
}
_COLLISION_STYLE = {
    "box":(234,179,8),"fill":(234,179,8,50),
    "label_bg":(234,179,8,200),"label_text":(0,0,0),"display":"⚠ Collision",
}

BOX_THICKNESS  = 3
CORNER_MAX     = 16
LABEL_FONT_SZ  = 14          # base size; overridden by image-adaptive logic below
LABEL_PAD      = 4
MIN_BOX_PX     = 12     # FIX 3: increased from 6
DARK_THRESHOLD = 50.0   # FIX 2: mean pixel below this = dark image

REF_WIDTH_FOR_FONT = 1200   # px — design reference width (screen / web)
# Font size scales linearly: at REF_WIDTH the default 14px is used;
# at 4961px (300 DPI A3) it becomes ~58px so labels are visible after downscale.


def _load_font(size=LABEL_FONT_SZ):
    for fp in ["C:/Windows/Fonts/arial.ttf",
               "C:/Windows/Fonts/Arial.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
               "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
               "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"]:
        if os.path.exists(fp):
            try: return ImageFont.truetype(fp, size)
            except: pass
    return ImageFont.load_default()


def _text_size(font, text):
    try:
        bb = font.getbbox(text); return bb[2]-bb[0], bb[3]-bb[1]
    except: return len(text)*8, 14


def _ensure_visible_background(img: Image.Image) -> Image.Image:
    """
    FIX 2: If image is too dark, apply contrast enhancement.
    Preserves original if already bright enough.
    """
    arr = np.array(img)
    mean_brightness = arr.mean()
    if mean_brightness < DARK_THRESHOLD:
        print(f"    [annotate] Dark image detected (mean={mean_brightness:.1f}) — "
              f"applying contrast enhancement")
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(2.5)
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(1.8)
    return img


def _draw_one_box(draw, bbox, style, label, font, img_w, img_h, collision=False):
    x0,y0,x1,y1 = bbox
    x0=max(0,x0); y0=max(0,y0); x1=min(img_w,x1); y1=min(img_h,y1)
    if (x1-x0)<MIN_BOX_PX or (y1-y0)<MIN_BOX_PX: return
    s = _COLLISION_STYLE if collision else style

    # Semi-transparent fill (alpha=25) — lets drawing text show through clearly
    fill_rgba = s.get("fill")
    if fill_rgba and len(fill_rgba) == 4:
        # Override alpha to 25 for maximum transparency
        fill_rgba = (fill_rgba[0], fill_rgba[1], fill_rgba[2], 25)
    if fill_rgba:
        draw.rectangle([x0,y0,x1,y1], fill=fill_rgba)

    # Box border
    if collision:
        seg=20; c=s["box"]; lw=BOX_THICKNESS+1
        for xx in range(x0,x1,seg*2):
            draw.line([(xx,y0),(min(xx+seg,x1),y0)],fill=c,width=lw)
            draw.line([(xx,y1),(min(xx+seg,x1),y1)],fill=c,width=lw)
        for yy in range(y0,y1,seg*2):
            draw.line([(x0,yy),(x0,min(yy+seg,y1))],fill=c,width=lw)
            draw.line([(x1,yy),(x1,min(yy+seg,y1))],fill=c,width=lw)
    else:
        draw.rectangle([x0,y0,x1,y1], outline=s["box"], width=BOX_THICKNESS)

    # Corner tick marks
    cl=min(CORNER_MAX,(x1-x0)//4,(y1-y0)//4); c=s["box"]; lw=BOX_THICKNESS+1
    draw.line([(x0,y0),(x0+cl,y0)],fill=c,width=lw)
    draw.line([(x0,y0),(x0,y0+cl)],fill=c,width=lw)
    draw.line([(x1,y0),(x1-cl,y0)],fill=c,width=lw)
    draw.line([(x1,y0),(x1,y0+cl)],fill=c,width=lw)
    draw.line([(x0,y1),(x0+cl,y1)],fill=c,width=lw)
    draw.line([(x0,y1),(x0,y1-cl)],fill=c,width=lw)
    draw.line([(x1,y1),(x1-cl,y1)],fill=c,width=lw)
    draw.line([(x1,y1),(x1,y1-cl)],fill=c,width=lw)

    if label:
        tw,th = _text_size(font,label)
        pad = LABEL_PAD
        # Preferred position: above the box
        lx = x0
        ly = y0 - th - pad*2 - 2
        if ly < 0:
            # Not enough room above — place below
            ly = y1 + 2
        if ly + th + pad*2 > img_h:
            # Still out of bounds — clamp to top
            ly = max(0, y0)
        # Clamp x so label doesn't exceed right edge
        lx = min(lx, max(0, img_w - tw - pad*2 - 2))
        draw.rectangle([lx, ly, lx+tw+pad*2, ly+th+pad*2], fill=s["label_bg"])
        draw.text((lx+pad, ly+pad), label, fill=s["label_text"], font=font)


def _add_legend(img, categories, font, counts=None, collision_count=0):
    lh=46; out=Image.new("RGB",(img.width,img.height+lh),(245,245,245))
    out.paste(img,(0,0)); draw=ImageDraw.Draw(out); x=16; y_c=img.height+lh//2
    for cat in categories:
        style=CATEGORY_STYLES.get(cat,_DEFAULT_STYLE); sw=16
        draw.rectangle([x,y_c-sw//2,x+sw,y_c+sw//2],fill=style["box"])
        # FIX 5: show count in legend
        n = counts.get(cat, 0) if counts else ""
        label = f"{style['display']} ({n})" if n else style['display']
        tw,_ = _text_size(font,label)
        draw.text((x+sw+5,y_c-8),label,fill=(50,50,50),font=font)
        x += sw+tw+28
    if collision_count:
        label=f"⚠ {collision_count} collision(s)"; tw,_=_text_size(font,label)
        draw.rectangle([x,y_c-10,x+tw+12,y_c+10],fill=_COLLISION_STYLE["box"])
        draw.text((x+6,y_c-8),label,fill=_COLLISION_STYLE["label_text"],font=font)
    return out


def _add_ungrounded_overlay(img, ungrounded, font):
    if not ungrounded: return img
    lines = ["NOT GROUNDED:"] + [
        f"  {gf.field.split('.',1)[-1]} = {gf.value!r}"
        for gf in ungrounded[:12]
    ]
    if len(ungrounded)>12: lines.append(f"  ... +{len(ungrounded)-12} more")
    lh=18; bw=460; bh=len(lines)*lh+16
    panel=Image.new("RGBA",(bw,bh),(30,30,30,200)); d=ImageDraw.Draw(panel)
    for i,line in enumerate(lines):
        color=(255,220,50) if i==0 else (220,220,220)
        d.text((8,8+i*lh),line,fill=color,font=font)
    out=img.copy().convert("RGBA"); out.paste(panel,(10,10),panel)
    return out.convert("RGB")


class DirectAnnotator:
    def __init__(self, page_img: Image.Image, show_labels: bool = True):
        # FIX 2: ensure visible background at construction time
        self.page_img   = _ensure_visible_background(page_img)
        self.img_w, self.img_h = self.page_img.size
        self.show_labels = show_labels
        # Scale font size so labels are legible at any DPI:
        # REF_WIDTH_FOR_FONT=1200px → 14px; 4961px (300DPI A3) → ~58px
        adaptive_sz = max(LABEL_FONT_SZ, int(self.img_w / REF_WIDTH_FOR_FONT * LABEL_FONT_SZ))
        self.font = _load_font(adaptive_sz)
        print(f"    [annotate] Image {self.img_w}x{self.img_h}px, font size={adaptive_sz}px")

    def _render(self, fields, categories, collision_count=0, counts=None):
        canvas = self.page_img.copy().convert("RGBA")
        draw   = ImageDraw.Draw(canvas, "RGBA")
        for gf in fields:
            # Skip suppressed duplicates (bbox_px=None)
            if not gf.grounded:
                continue
            style = CATEGORY_STYLES.get(gf.category, _DEFAULT_STYLE)
            label = None
            if self.show_labels:
                # Show full raw_text (e.g. "R3 TYP", "90° TYP") not just value
                # Fall back to value if raw_text not available on GroundedField
                display_val = getattr(gf, 'raw_text', None) or gf.value
                display_val = display_val[:32]+"…" if len(display_val)>32 else display_val
                label = ("⚠ " if gf.collision else "") + display_val
            _draw_one_box(draw, gf.bbox_px, style, label, self.font,
                          self.img_w, self.img_h, gf.collision)
        img_rgb = canvas.convert("RGB")
        if categories:
            img_rgb = _add_legend(img_rgb, categories, self.font, counts, collision_count)
        return img_rgb

    def annotate_category(self, grounded_task: GroundedTask, output_folder: str) -> dict:
        out_dir = Path(output_folder); out_dir.mkdir(parents=True, exist_ok=True)
        cat       = grounded_task.category
        # FIX 1: only truly grounded (bbox_px not None)
        grounded  = [f for f in grounded_task.fields if f.grounded]
        ungrounded= [f for f in grounded_task.fields if not f.grounded]
        colls     = grounded_task.collision_count
        counts    = {cat: len(grounded)}
        img = self._render(grounded, [cat], colls, counts)
        if ungrounded: img = _add_ungrounded_overlay(img, ungrounded, self.font)
        filename = f"annotated_{cat}.png"
        filepath = out_dir / filename
        img.save(filepath, format="PNG")
        print(f"    [annotate_v3] {cat}: {len(grounded)} drawn, "
              f"{len(ungrounded)} ungrounded, {colls} collisions → {filepath}")
        return {
            "category":         cat,
            "detection_count":  len(grounded),
            "grounded_count":   len(grounded),
            "ungrounded_count": len(ungrounded),
            "collision_count":  colls,
            "image_path":       str(filepath),
            "image_filename":   filename,
            "detections":       [f.to_dict() for f in grounded_task.fields],
        }

    def annotate_all(self, grounded_tasks: dict, output_folder: str) -> dict:
        out_dir = Path(output_folder); out_dir.mkdir(parents=True, exist_ok=True)
        per_category   = {}
        all_grounded   = []
        all_ungrounded = []
        active_cats    = []
        total_colls    = 0
        cat_counts     = {}

        for cat, gtask in grounded_tasks.items():
            result = self.annotate_category(gtask, output_folder)
            per_category[cat] = result
            g  = [f for f in gtask.fields if f.grounded]
            ug = [f for f in gtask.fields if not f.grounded]
            if g:
                all_grounded.extend(g)
                active_cats.append(cat)
                cat_counts[cat] = len(g)
            all_ungrounded.extend(ug)
            total_colls += gtask.collision_count

        combined_path = None
        if all_grounded:
            combined = self._render(all_grounded, active_cats, total_colls, cat_counts)
            if all_ungrounded:
                combined = _add_ungrounded_overlay(combined, all_ungrounded, self.font)
            combined_path = out_dir / "annotated_all.png"
            combined.save(combined_path, format="PNG")
            print(f"    [annotate_v3] COMBINED: {len(all_grounded)} drawn, "
                  f"{len(all_ungrounded)} ungrounded, {total_colls} collisions")

            old = self.show_labels
            self.show_labels = False
            clean = self._render(all_grounded, active_cats, total_colls, cat_counts)
            self.show_labels = old
            clean.save(out_dir / "annotated_all_clean.png", format="PNG")

        base_path = out_dir / "base_page.png"
        self.page_img.save(base_path, format="PNG")

        manifest = {
            "image_size":        [self.img_w, self.img_h],
            "total_detections":  len(all_grounded),
            "total_collisions":  total_colls,
            "total_ungrounded":  len(all_ungrounded),
            "engine":            "direct_v3",
            "categories": {
                cat: {
                    "count":       info["grounded_count"],
                    "image":       info["image_filename"],
                    "color":       CATEGORY_STYLES.get(cat, _DEFAULT_STYLE)["box"],
                    "grounded":    info["grounded_count"],
                    "ungrounded":  info["ungrounded_count"],
                    "collisions":  info["collision_count"],
                }
                for cat, info in per_category.items()
            },
            "combined_image": "annotated_all.png" if combined_path else None,
            "clean_image":    "annotated_all_clean.png" if all_grounded else None,
            "base_image":     "base_page.png",
            "all_detections": [f.to_dict() for f in all_grounded],
            "ungrounded_fields": [f.to_dict() for f in all_ungrounded],
        }
        manifest_path = out_dir / "detection_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, ensure_ascii=False)

        return {
            "total_detections":  len(all_grounded),
            "total_collisions":  total_colls,
            "total_ungrounded":  len(all_ungrounded),
            "combined_image":    str(combined_path) if combined_path else None,
            "base_image":        str(base_path),
            "per_category":      per_category,
            "manifest_path":     str(manifest_path),
            "manifest":          manifest,
        }


def run_direct_annotation(page_img, grounded_tasks, output_folder, show_labels=True):
    return DirectAnnotator(page_img, show_labels).annotate_all(grounded_tasks, output_folder)