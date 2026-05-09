"""
Run YOLO on each page of a PDF: render pages to images, predict, save annotated results.

Edit the variables below, then run:
  python test.py

Requires: ultralytics, PyMuPDF, Pillow (see requirements.txt).
"""

from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image
from ultralytics import YOLO

# --- set your paths here (same folder as this script by default) ---
_ROOT = Path(__file__).resolve().parent

PDF_PATH = _ROOT / "diagrams/18_1120_001.pdf"
MODEL_PATH = _ROOT / "yolo11n.pt"
OUTPUT_DIR = _ROOT / "yolo_pdf_output"

DPI = 150
CONFIDENCE = 0.25


def pdf_page_images(pdf_path: Path, dpi: float = 150):
    """Yield (page_index_0based, PIL RGB image) for each page."""
    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    try:
        for i in range(len(doc)):
            page = doc.load_page(i)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            yield i, img
    finally:
        doc.close()


def main() -> None:
    pdf_path = Path(PDF_PATH).expanduser().resolve()
    model_path = Path(MODEL_PATH).expanduser().resolve()
    if not pdf_path.is_file():
        raise SystemExit(f"PDF not found: {pdf_path}")
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")

    out_dir = Path(OUTPUT_DIR).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {model_path}")
    model = YOLO(str(model_path))

    stem = pdf_path.stem
    print(f"Processing PDF: {pdf_path}")
    for page_idx, pil_img in pdf_page_images(pdf_path, dpi=DPI):
        results = model.predict(
            pil_img,
            conf=CONFIDENCE,
            verbose=False,
        )
        r = results[0]
        names = r.names or {}
        lines = []
        if r.boxes is not None and len(r.boxes):
            for b in r.boxes:
                cls_id = int(b.cls[0])
                conf = float(b.conf[0])
                label = names.get(cls_id, str(cls_id))
                lines.append(f"  {label}: {conf:.2f}")
        else:
            lines.append("  (no detections)")

        print(f"Page {page_idx + 1}:")
        print("\n".join(lines))

        plot = r.plot()
        out_path = out_dir / f"{stem}_page_{page_idx + 1:04d}.jpg"
        Image.fromarray(plot[..., ::-1]).save(out_path, quality=95)
        print(f"  saved: {out_path}")

    print(f"Done. Annotated pages in: {out_dir}")


if __name__ == "__main__":
    main()
