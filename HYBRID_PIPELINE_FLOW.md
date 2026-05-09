# Hybrid Annotation Pipeline Flow

This document explains the complete flow when you select a PDF and click **▶ Run Pipeline** in the Annotate Drawing UI.

---

## 1. User Action (UI)

### What You Do
1. Navigate to **Annotate Drawing** page (`/annotate`)
2. Select a drawing from the dropdown (e.g., `drawing_001.pdf`)
3. Select VLM model (e.g., `nvidia_llama90b_vision`) or "No VLM"
4. Set DPI (300 or 600)
5. Toggle YOLO view detection and VLM classification
6. Click **▶ Run Pipeline**

### What Happens in the Browser
The JavaScript sends a POST request:
```javascript
POST /api/annotate/<drawing_id>
Body: {
  "model_key": "nvidia_llama90b_vision",
  "dpi": 300,
  "use_vlm": true,
  "use_yolo": true,
  "page_index": 0
}
```

---

## 2. Route Handler (`routes.py`)

### Endpoint: `@api_bp.route("/annotate/<int:drawing_id>", methods=["POST"])`

**File:** `routes.py` (lines 758-827)

**What it does:**
1. Fetches the `Drawing` record from database by `drawing_id`
2. Reads POST body parameters (model_key, dpi, use_vlm, use_yolo, page_index)
3. Captures values **before spawning thread** (to avoid Flask app context issues):
   - `pdf_path` = `drawing.file_path`
   - `drawing_name` = `drawing.original_name`
   - `output_folder` = `current_app.config["OUTPUT_FOLDER"]`
   - `app_config` = dict copy of Flask config
4. Generates a unique `job_id` (UUID)
5. Creates output directory: `outputs/annotations/<job_id>/`
6. Stores job state in memory: `_ANNOTATE_STATE[job_id]`
7. Spawns a **background thread** to run the pipeline
8. Returns `{"job_id": "...", "status": "running"}` to browser

**Background Thread Function (`_run`):**
```python
def _run():
    try:
        from modules.hybrid_pipeline import HybridExtractionPipeline
        
        # Progress callback
        def _cb(evt):
            _ANNOTATE_STATE[job_id]["progress"].append(evt)
        
        # Initialize pipeline
        pipeline = HybridExtractionPipeline(
            app_config=app_config,
            model_key=model_key,
            dpi=dpi,
            use_vlm=use_vlm,
            use_yolo=use_yolo,
            progress_callback=_cb,
        )
        
        # Run pipeline
        result = pipeline.process(
            pdf_path=pdf_path,
            output_dir=str(output_dir),
            page_index=page_index,
        )
        
        # Update state to done
        _ANNOTATE_STATE[job_id]["status"] = "done"
        _ANNOTATE_STATE[job_id]["result"] = result
    except Exception as exc:
        _ANNOTATE_STATE[job_id]["status"] = "failed"
        _ANNOTATE_STATE[job_id]["error"] = str(exc)
```

---

## 3. Browser Polling

After the POST returns, the JavaScript starts polling every 2 seconds:

```javascript
GET /api/annotate/status/<job_id>
```

**Endpoint:** `@api_bp.route("/annotate/status/<job_id>")` (lines 824-839)

Returns current job state:
```json
{
  "job_id": "...",
  "status": "running",  // or "done" or "failed"
  "progress": [
    {"step": "render", "message": "Rendered page 0 at 300 DPI"},
    {"step": "yolo", "message": "Detected 3 view boxes"},
    ...
  ],
  "result": null,  // or result dict when done
  "error": null
}
```

The UI updates the progress log in real-time from the `progress` array.

---

## 4. Hybrid Pipeline (`modules/hybrid_pipeline.py`)

**File:** `modules/hybrid_pipeline.py` (395 lines)

**Class:** `HybridExtractionPipeline`

**Main Method:** `process(pdf_path, output_dir, page_index)`

### Step-by-Step Flow (15 Steps)

#### Step 1: Render PDF to Image
- **Module:** `PDFRenderer` (existing)
- **Action:** Renders the PDF page at specified DPI (300 or 600)
- **Output:** PNG image file (e.g., `page_0_300dpi.png`)
- **Progress callback:** `{"step": "render", "message": "Rendered page 0 at 300 DPI"}`

#### Step 2: Detect Drawing Layout Regions
- **Module:** `RegionDetector` (existing)
- **Action:** Detects title_block, BOM, notes, drawing_body regions using keyword scoring
- **Output:** Region bounding boxes (e.g., `title_block: (2920, 1981, 4784, 3330)`)
- **Progress callback:** `{"step": "regions", "message": "Detected title_block, notes, drawing_body"}`

#### Step 3: YOLO View Detection
- **Module:** `ViewDetectorYOLO` (existing)
- **Action:** Runs YOLO model to detect drawing views
- **Output:** List of view bounding boxes (e.g., 3 views)
- **Progress callback:** `{"step": "yolo", "message": "Detected 3 view boxes"}`

#### Step 4: Extract Text via OCR
- **Module:** `OCREngine` (new: `modules/ocr_engine.py`)
- **Action:** Runs OCR with fallback chain:
  1. **PaddleOCR** (primary) - high accuracy for engineering drawings
  2. **EasyOCR** (fallback) - CPU-friendly
  3. **PyMuPDF** (fallback) - PDF native text extraction
- **Symbol normalization:** Converts mis-read symbols (Ø, ⌀, ±, ⊥, ⌖)
- **Output:** List of `OCRItem` objects with text, bbox, confidence
- **Progress callback:** `{"step": "ocr", "message": "OCR extracted 127 text items"}`

#### Step 5: Rule-Based Classification
- **Module:** `RuleClassifier` (new: `modules/rule_classifier.py`)
- **Action:** Classifies OCR text using regex patterns:
  - **Dimensions:** `r'\d+\.?\d*\s*[x×X]\s*\d+\.?\d*'` (e.g., "10.5 x 20.3")
  - **Tolerances:** `r'±\s*\d+\.?\d*'` (e.g., "±0.05")
  - **GD&T/FCF:** `r'⌖\s*[A-Z][A-Z0-9]*'` (e.g., "⌖A")
  - **Datum:** `r'[A-Z]\|?'` (e.g., "A", "B|")
  - **Exclusions:** Patterns to ignore (single letters, page numbers)
- **Output:** List of classified items with category
- **Progress callback:** `{"step": "rule_classifier", "message": "Classified 45 items via rules"}`

#### Step 6: VLM Classification (if enabled)
- **Module:** `VLMClient` (existing) + new prompt
- **Prompt:** `VLM_ANNOTATION_CLASSIFIER` (new: `modules/prompts/__init__.py`)
- **Action:** Sends cropped view images to VLM with classification prompt
- **Prompt asks VLM to classify each annotation as:**
  - `dimension`
  - `tolerance`
  - `gdt_fcf`
  - `datum`
  - `needs_review`
- **Output:** VLM response with JSON classification
- **Progress callback:** `{"step": "vlm", "message": "VLM classified 32 items"}`

#### Step 7: Merge Results from All Sources
- **Module:** `HybridExtractionPipeline.merge_results()`
- **Action:** Combines items from:
  - OCR + rule classifier
  - VLM classification
  - YOLO detection (if applicable)
- **Output:** Unified list of all detected items
- **Progress callback:** `{"step": "merge", "message": "Merged 89 items from 3 sources"}`

#### Step 8: Deduplication
- **Module:** `Deduplicator` (new: `modules/deduplicator.py`)
- **Action:** Removes duplicates using:
  - **IoU (Intersection over Union)** - overlapping bounding boxes
  - **Text similarity** - same text content
  - **Source priority:** OCR > VLM > rule > YOLO
- **Output:** Deduplicated item list
- **Progress callback:** `{"step": "dedup", "message": "Removed 12 duplicates, 77 unique items"}`

#### Step 9: Coordinate Mapping
- **Module:** `HybridExtractionPipeline.map_coordinates()`
- **Action:** Converts image pixel coordinates to PDF point coordinates
  - Uses DPI scaling factor (72 DPI = 1 PDF point)
- **Output:** Items with both `bbox_image` and `bbox_pdf`
- **Progress callback:** `{"step": "coordinates", "message": "Mapped coordinates to PDF points"}`

#### Step 10: Annotate PDF
- **Module:** `AnnotationEngineV3` (new: `modules/annotation_engine_v3.py`)
- **Action:** Adds colored borders to original PDF using PyMuPDF (fitz):
  - **Blue (#3B82F6):** dimensions
  - **Orange (#F97316):** tolerances
  - **Purple (#A855F7):** GD&T/FCF and datums
  - **Red dashed (#EF4444):** needs_review
- **Output:** Annotated PDF file (e.g., `annotated.pdf`)
- **Progress callback:** `{"step": "annotate_pdf", "message": "Annotated PDF with 77 colored boxes"}`

#### Step 11: Annotate Preview Image
- **Module:** `AnnotationEngineV3`
- **Action:** Draws colored borders on the rendered PNG image using PIL
- **Output:** Annotated PNG with legend at bottom
- **Progress callback:** `{"step": "annotate_png", "message": "Annotated preview PNG"}`

#### Step 12: Format JSON Output
- **Module:** `JSONFormatter` (new: `modules/json_formatter.py`)
- **Action:** Formats extraction results as item-based JSON:
  ```json
  {
    "drawing_info": {...},
    "summary": {
      "dimensions_count": 45,
      "tolerances_count": 12,
      "gdt_fcf_count": 8,
      "datum_count": 5,
      "needs_review_count": 7,
      "total_items": 77
    },
    "items": [
      {
        "id": 1,
        "category": "dimension",
        "raw_text": "10.5 x 20.3",
        "normalized_text": "10.5×20.3",
        "bbox_image": [100, 200, 300, 250],
        "bbox_pdf": [24, 48, 72, 60],
        "confidence": 0.95,
        "status": "extracted",
        "source": "ocr"
      },
      ...
    ]
  }
  ```
- **Output:** JSON file (e.g., `extraction.json`)
- **Progress callback:** `{"step": "json", "message": "Formatted item-based JSON"}`

#### Step 13: Return Result
- **Module:** `HybridExtractionPipeline`
- **Action:** Returns result dict with file paths:
  ```python
  {
    "annotated_pdf": "path/to/annotated.pdf",
    "preview_png": "path/to/annotated.png",
    "json_file": "path/to/extraction.json",
    "summary": {...}
  }
  ```
- **Progress callback:** `{"step": "complete", "message": "Pipeline complete"}`

---

## 5. UI Updates (When Done)

When the browser polls and receives `status: "done"`, the UI:

1. Shows summary counts (dimensions, tolerances, GD&T, datums, needs_review)
2. Enables 3 download buttons:
   - **⬇ Annotated PDF** - links to `/api/annotate/download/<job_id>/pdf`
   - **⬇ Preview PNG** - links to `/api/annotate/download/<job_id>/png`
   - **⬇ Extraction JSON** - links to `/api/annotate/download/<job_id>/json`
3. Displays the annotated preview image inline

---

## 6. Download Endpoint

**Endpoint:** `@api_bp.route("/annotate/download/<job_id>/<file_type>")` (lines 842-867)

**What it does:**
1. Retrieves job state from `_ANNOTATE_STATE`
2. Maps `file_type` to result path:
   - `pdf` → `result["annotated_pdf"]`
   - `png` → `result["preview_png"]`
   - `json` → `result["json_file"]`
3. Sends file as download attachment using Flask's `send_file`

---

## Module Dependencies

```
routes.py
  └─> HybridExtractionPipeline (modules/hybrid_pipeline.py)
       ├─> PDFRenderer (existing)
       ├─> RegionDetector (existing)
       ├─> ViewDetectorYOLO (existing)
       ├─> OCREngine (new: modules/ocr_engine.py)
       │    ├─> PaddleOCR
       │    ├─> EasyOCR
       │    └─> PyMuPDF
       ├─> RuleClassifier (new: modules/rule_classifier.py)
       ├─> VLMClient (existing) + new prompt
       ├─> Deduplicator (new: modules/deduplicator.py)
       ├─> AnnotationEngineV3 (new: modules/annotation_engine_v3.py)
       │    ├─> PyMuPDF (fitz) for PDF annotation
       │    └─> PIL for image annotation
       └─> JSONFormatter (new: modules/json_formatter.py)
```

---

## Output Files

After successful completion, you get:

| File | Location | Description |
|---|---|---|
| `annotated.pdf` | `outputs/annotations/<job_id>/annotated.pdf` | Original PDF with colored borders |
| `annotated.png` | `outputs/annotations/<job_id>/annotated.png` | Rendered image with colored borders + legend |
| `extraction.json` | `outputs/annotations/<job_id>/extraction.json` | Item-based extraction results |

---

## Color Scheme

| Category | Color | Hex Code |
|---|---|---|
| Dimension | Blue | `#3B82F6` |
| Tolerance | Orange | `#F97316` |
| GD&T / FCF | Purple | `#A855F7` |
| Datum | Purple | `#A855F7` |
| Needs Review | Red (dashed) | `#EF4444` |

---

## Key Design Decisions

1. **Background Thread:** Pipeline runs in a separate thread so UI remains responsive
2. **App Context Capture:** Flask config captured before thread to avoid context errors
3. **OCR Fallback Chain:** PaddleOCR → EasyOCR → PyMuPDF ensures text extraction always works
4. **Rule + VLM Hybrid:** Rules catch obvious patterns, VLM handles complex cases
5. **IoU Deduplication:** Removes overlapping detections from multiple sources
6. **Source Priority:** OCR > VLM > rule > YOLO for conflicts
7. **Coordinate Mapping:** Converts image pixels to PDF points for accurate PDF annotation
