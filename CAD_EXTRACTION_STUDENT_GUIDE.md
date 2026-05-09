# Engineering drawing extraction — student guide

This document explains **what happens from the moment you upload a PDF** through **running an extraction session**, using your real log (session **27**) as an example. It also walks through the **NVIDIA / Llama vision pipeline** implemented in `nvidia_testing.py`.

---

## Current flow in this project (how it works today)

Use this section as the **single checklist** for what actually runs in this repo. Later parts (for example session **27** log walk-through) go deeper with the same stages.

### A) Web — where the code runs

| Step | What happens | Main files |
|------|----------------|------------|
| 1 | You upload a PDF | `routes.py` → `POST /api/drawings/upload` → file in `uploads/`, row in DB |
| 2 | You start extraction from **Evaluate** | `routes.py` → `POST /api/sessions` → `POST .../run-extractor` |
| 3 | Background worker runs the model pipeline | `routes.py` (`_run_extractor_worker`) → `modules/extractor_bridge.py` → **`nvidia_testing.process_page`** (only if you select **NVIDIA Llama 3.2 90B Vision**) |
| 4 | Progress and artifacts in the browser | Poll `GET .../extraction-progress`; PNGs via `GET .../artifacts/<path>` |

**Scope:** **YOLO**, **dual annotations (A vs B)**, and **`yolo_detection_preview.png`** are wired on the **`nvidia_testing`** path only. Gemma (`gemma_model.py`) and Phi (`phi_3.5.py`) use other `process_page` implementations unless you port the same logic.

### B) Inside `nvidia_testing.process_page` (page 0, 300 DPI)

1. **Stage 0A — Evidence** (`coordinate_evidence.py`): PDF text + geometry → `EvidenceStore` (words/lines/blocks with pixel boxes).
2. **Stage 0B — Layout** (`region_detector.py`): title block, BOM, notes, drawing body, `has_bom`.
3. **Stage 0C — YOLO** (`modules/view_detector_yolo.py`): runs **`my_model.pt`** on the same raster → **`yolo_views.json`**, **`yolo_detection_preview.png`** (green = padded crop used for VLM; orange = raw box filtered out; thin yellow = raw box). If YOLO is off or weights are missing, this stage is skipped.
4. **Render page image** + plain text + default unit (`nvidia_testing.py`, PyMuPDF + PIL).
5. **Task 1 — Title block:** cropped region + VLM.
6. **Task 2 — Dimensions:** full-page VLM; **if at least one YOLO view is kept**, also VLM per view crop → lists are **merged** and deduped; a **full-page-only** copy is retained for the baseline path.
7. **Task 3 — GD&T:** same pattern as dimensions when YOLO views exist.
8. **Task 4:** placeholder / skipped comparison JSON.
9. **Task 5 — Reliability:** JSON and hallucination-style summaries.
10. **Task 6 — BOM:** VLM only when `has_bom`; otherwise empty with skip reason.
11. **Task 7 — Notes:** full-page VLM.
12. **Stage 1B–1C** (`extraction_selector.py`): score picks, **decontamination** (for example GD&T removed from dimension lists where appropriate).
13. **Stage 2 — Grounding** (`grounding_engine.py`): attach `bbox_px` using evidence + region hints → **`task1`…`task7` JSON** (merged path for tasks 2 and 3).
14. **Stage 2b — Baseline grounding** (only when YOLO ran): full-page-only dimensions and GD&T through the same selector rules → **`task2_dimensions_baseline.json`**, **`task3_gdt_baseline.json`**.
15. **Stage 3 — Annotation** (`annotation_engine_v2.py`):
    - **Flow A:** **`annotations_baseline/`** — baseline dimensions/GD&T plus same title block, BOM, notes grounding.
    - **Flow B:** **`annotations/`** — merged YOLO + VLM dimensions/GD&T (primary production overlays).

**Evaluate page events:** `_annotations_baseline` powers **column A**; `_annotations` powers **column B** (or the only column when there is no baseline run).

### C) Two pipelines side by side

| Mode | Stage 0C (YOLO) | Dimensions / GD&T VLM | Evaluate annotations |
|------|-----------------|------------------------|----------------------|
| Normal | Off or no views kept | Full page only | **B** only — `annotations/` |
| YOLO integrated | On, ≥1 view kept | Full page + per-view crops, then merge | **A** — `annotations_baseline/` vs **B** — `annotations/` |

### D) Typical output folder (`dpi_300`)

```text
outputs/sessions/<SESSION_ID>/s<SESSION>_<drawing_stem>_results/dpi_300/
  yolo_views.json
  yolo_detection_preview.png
  task1_title_block.json … task7_notes.json
  task2_dimensions_baseline.json    ← when YOLO ran
  task3_gdt_baseline.json           ← when YOLO ran
  annotations/                      ← flow B (merged)
  annotations_baseline/             ← flow A, when YOLO ran
  summary.json
```

Session-level merge may also produce **`session_combined.json`** under `outputs/sessions/<SESSION_ID>/` (via `extractor_bridge` and `modules/task_json_merge`).

### E) Backend chain (NVIDIA path)

`routes.py` → `modules/extractor_bridge.py` → **`nvidia_testing.py`** → `coordinate_evidence.py`, `region_detector.py`, `modules/view_detector_yolo.py`, `extraction_selector.py`, `grounding_engine.py`, `annotation_engine_v2.py` — plus **`config.py`** for paths. NVIDIA HTTP calls and prompts are defined in **`nvidia_testing.py`**.

---

## Part 1 — Big picture (what the system is for)

You have **CAD / engineering drawings** (often exported as **PDF**). A human can read title blocks, dimensions, GD&T symbols, BOM tables, and notes. This project **automates “reading”** those elements by:

1. **Rendering** the PDF page to a **high-resolution image** (e.g. 300 DPI).
2. **Building an “evidence layer”** from the PDF: every piece of text the PDF actually contains, with **pixel bounding boxes** (so we can anchor predictions to real locations).
3. **Detecting layout regions** (title block, notes, BOM area, main view) so the model is not guessing blindly.
4. Calling a **vision-language model (VLM)** with **structured prompts** so it returns **JSON** (not prose).
5. **Grounding**: matching each extracted field to text in the evidence layer → precise **x,y** boxes on the image.
6. **Annotating**: drawing colored boxes on the page image so you can **see** what was found.
7. **Saving** JSON + PNG artifacts under `outputs/sessions/<session_id>/`.

**Expected mindset:** the VLM “describes what it sees,” but the evidence layer and grounding make outputs **traceable** (boxes on the drawing) instead of free-floating guesses.

---

## Part 2 — Step-by-step: you upload a PDF

### Step A — Browser → Flask

- You open **`/upload`** and choose a file.
- The frontend sends **`POST /api/drawings/upload`** with form field **`file`** (and optional **`description`**).

### Step B — Validation and save

The server (`routes.py`, `upload_drawing`):

1. Checks that a file was sent and the name is not empty.
2. Checks the extension is allowed (**only `.pdf`** per `config.py`).
3. Sanitizes the filename and adds a **UUID prefix** so uploads never collide.
4. Saves the file under **`uploads/`** (see `Config.UPLOAD_FOLDER`).

### Step C — PDF metadata → database

Still in `upload_drawing`:

1. **`PDFRenderer.get_page_count(...)`** opens the PDF and counts pages.
2. A **`Drawing`** row is created in SQLite with:
   - stored filename, path, size,
   - page count,
   - optional description,
   - timestamp.

### Step D — What you “get” right after upload

**API response (JSON):** message + `drawing` object (includes `id`, filenames, etc.).

**On disk:**

- Original PDF: `uploads/<uuid>_<yourname>.pdf`

**In the app:**

- The drawing appears on the home page and in **Evaluate** drawing dropdown.

At this point **no AI has run** — only file storage + DB record.

#### Mini example (student view) — upload

You choose **`Bracket_18_1208_002.pdf`**. After upload, the server might store **`uploads/a1b2c3d4_Bracket_18_1208_002.pdf`** and the database row says **`id: 3`**, **`page_count: 1`**. On the home page you now see that filename — like **registering a textbook** in the library before anyone reads it.

---

## Part 3 — Step-by-step: you run extraction from the Evaluate page

From your terminal log:

```text
POST /api/sessions           → 201
POST /api/sessions/27/run-extractor → 202
GET  /api/sessions/27/extraction-progress?since=0 → 200  (repeated)
```

### Step A — Create a session

**`POST /api/sessions`** creates an **`EvalSession`** row with:

- which **drawing** (`drawing_id`),
- session **name**,
- **`selected_models`** (JSON list — e.g. NVIDIA Llama vision),
- **`selected_tasks`** (JSON list — what you want evaluated).

Status starts as **`pending`** (then **`running`** / **`done`** / **`failed`**).

### Step B — Start the extractor (background thread)

**`POST /api/sessions/<id>/run-extractor`** (`routes.py`):

1. Returns **`202 Accepted`** immediately — work continues in a **background thread** (`_run_extractor_worker`).
2. That worker loads the `Drawing`, finds the PDF path under `uploads/`, and creates an output folder:
   - **`outputs/sessions/<session_id>/...`**

### Step C — Which Python module runs?

`modules/extractor_bridge.py` maps model keys to modules:

| `model_key` in config     | Python module   |
|---------------------------|-----------------|
| `nvidia_llama90b_vision` | `nvidia_testing` |
| `gemma3_vision`          | `gemma_model`   |
| `phi35_vision`           | `phi_3.5`       |

For NVIDIA, it calls **`nvidia_testing.process_page(...)`** with **page index 0** and **DPI 300** (as wired in `run_model_extraction`).

### Step D — Progress polling (why the log shows many GETs)

The UI repeatedly calls:

**`GET /api/sessions/27/extraction-progress?since=N`**

- **`since`** means “give me events **after** index N.”
- Your early log sometimes shows **`since=0` every time** — that can happen if the client does not advance `since` with the `next` value from the response, or if the backend clears/replaces event buffers in edge cases. When it works optimally, `since` increases and you see only **new** events each poll.

### Step E — Serving images to the browser

When extraction finishes generating annotated PNGs, the UI requests them via:

**`GET /api/sessions/<id>/artifacts/<relative_path>`**

Your log shows 200 responses for paths like:

`.../dpi_300/annotations/annotated_title_block.png`

That is the server **safely** serving files from the session output folder.

#### Mini example (student view) — Evaluate session

You enter session name **`March_test`**, select **drawing id 3**, tick **NVIDIA** only, submit. The UI gets **`session_id: 31`**, then **`202`** from `run-extractor`. While you wait, each **`extraction-progress`** response can append events like “title block done,” “dimensions done,” and finally **`_annotations`** with image URLs. When status is **`done`**, column **A/B** on the Annotations card fills — like watching a **progress bar** on a long homework autograder run.

---

## Part 4 — Reading your console log line by line (session 27)

Below is a **plain-English translation** of the block you shared.

### Output folder

```text
Output folder: ...\outputs\sessions\27\s27_18_1208_002_results
```

- **`27`** = session id.
- **`s27_18_1208_002`** = safe id built from session + drawing stem (from `extractor_bridge.run_model_extraction`: `safe_id = f"s{session_id}_{drawing_stem}"`).
- Everything for this run (JSON, annotation PNGs) goes under here.

### Page render

```text
-- Page 0 at 300 DPI --
```

Only **page 0** is processed in the web integration (`extractor_bridge` calls `process_page` with `page_index=0`). 300 DPI means many pixels per inch — better for small dimensions text.

#### Mini example (student view) — page render

A **US Letter** page is ~8.5×11 in. At **300 DPI** that is about **2550×3300** pixels; your drawing might be **A3** or custom and end up **4961×3508**. Think: **one high-res photo** of the first sheet — every later stage (evidence, YOLO, VLM, grounding) assumes **this** bitmap size for pixel boxes. Page **2** of the PDF is ignored in the current web pipeline.

---

### Stage 0A — Coordinate evidence layer

```text
[Stage 0A] Building coordinate evidence layer...
[evidence] Page 0 @300dpi: 244 words, 112 lines, 67 blocks → 423 items
```

**Theory:** PDFs are not “just images.” They contain **text objects** with positions. The code uses PyMuPDF-style data to build an **`EvidenceStore`**: a searchable list of text snippets, each tied to a **rectangle in pixel space** on the rendered page.

**Why it matters:** later, when the VLM says “dimension is 12.5 mm,” we search the PDF text geometry to find **where** “12.5” appears and attach a bbox.

#### What exactly is inside the evidence layer?

Think of `EvidenceStore` as a **table of observations** extracted from the PDF page before AI reasoning starts.  
Each row usually stores:

- the detected text (`text`), for example `12.5`, `±0.1`, `A`, `MATERIAL`
- the level (`word`, `line`, or `block`)
- the location box (`x0, y0, x1, y1`) in page pixels at the chosen DPI
- optional metadata (page index, confidence/source, nearby context)

That is why your log says:

- `244 words` = very fine-grained pieces
- `112 lines` = grouped OCR/text lines
- `67 blocks` = larger layout chunks
- `423 items` = total searchable evidence entries

The system keeps multiple levels because each later task needs different granularity:

- dimensions often match best at **word level** (`12.5`, `R5`, `0.2`)
- notes or long title fields often match better at **line/block level**

#### Mini example (student view)

Suppose the title block contains this printed line:

`DRAWING NO: 18-1208-002`

The evidence builder may create entries like:

- word: `DRAWING` with its bbox
- word: `NO:` with its bbox
- word: `18-1208-002` with its bbox
- line: `DRAWING NO: 18-1208-002` with one larger bbox
- block: title block paragraph region with an even larger bbox

Later, if the VLM returns JSON:

`{"drawing_number": "18-1208-002"}`

the grounding stage can search `EvidenceStore`, find the matching word/line, and attach a precise bounding box to that field.

#### Why this is critical for quality

Without Stage 0A, the model output is only text and you cannot verify where it came from on the drawing.  
With Stage 0A + grounding:

- you get **traceability** (field -> exact location)
- you can draw overlays confidently
- you can detect uncertain cases (no match, multiple collisions, weak match)
- you reduce hallucination risk because values should map to real page evidence

---

### Stage 0B — Layout region detection

```text
[Stage 0B] Detecting drawing layout regions...
[region_detector] ... title_block detected: (x0, y0, x1, y1)
[region_detector] no BOM table on this page
[region_detector] notes detected: (...)
[region_detector] drawing_body: (...)
[regions] has_bom=False
```

**Theory:** A **`RegionDetector`** analyzes blocks on the rendered page to approximate human layout:

- **Title block** — usually bottom-right corner; contains part number, revision, scale, etc.
- **BOM** — tabular list of parts (may be absent on some sheets).
- **Notes** — general tolerances, materials, “unless otherwise specified,” etc.
- **Drawing body** — main geometry view.

Rectangles are in **pixel coordinates** on the 300 DPI raster.

**`has_bom=False`** means “this page doesn’t look like it has a BOM table” — important for Task 6.

#### Mini example (student view) — Stage 0B

Picture one **A3-style** PDF: bottom-right has a box full of labels (`PART NO`, `REV`, `SCALE`). Top-left might say `NOTES:` with numbered bullets. The detector does **not** read your mind — it **scores text blocks** with keywords.

- It finds a cluster containing `DRAWN`, `CHECKED`, `MATERIAL` → labels that rectangle **title_block** `(2920, 1981, 4784, 3330)` in pixels.
- It finds a strip with `NOTE:` and `1.` `2.` → **notes** `(360, 3016, 2610, 3247)`.
- It looks for table headers like `SL NO`, `QTY`, `PART NO` → if missing, **`has_bom=False`** and **no BOM rectangle** (or `None`).
- **drawing_body** is “the rest” (main views) after subtracting those zones — so the pipeline knows *roughly* where the geometry lives vs the paperwork.

So: Stage 0B is like **highlighting regions with a highlighter** using word clues, not like understanding every line on the drawing.

#### Where a trained YOLO “view detector” fits (multi-view sheets)

Today, **Stage 0B** (`region_detector.py`) finds **semantic zones** using PDF text blocks and keywords: title block, BOM, notes, and one large **`drawing_body`** — “everything else” where views, dimensions, and GD&T usually live. It does **not** try to label **which** orthographic/section/detail view is which.

A **YOLO model trained on rendered drawing images** can output **bounding boxes for each view** (e.g. FRONT, TOP, SECTION A-A, DETAIL B). That solves a different problem: **splitting the main graphics area into multiple crops** instead of treating it as a single blob.

**Natural place in the pipeline**

1. **After the page raster exists, same DPI as the rest of the run**  
   In `nvidia_testing.process_page`, the full-page image is built after **Stage 0B**. **Stage 0C** runs YOLO on that **same DPI** image so boxes line up with evidence and grounding.

2. **Stage 0C — YOLO view detection (implemented for NVIDIA pipeline)**  
   - **Module:** `modules/view_detector_yolo.py`  
   - **Default weights:** project root `my_model.pt` (override with env `YOLO_VIEW_MODEL`).  
   - **Output:** list of view dicts with `bbox_px`, `confidence`, `class_name`, etc.  
   - **Filtering:** detections mostly inside **title_block / BOM / notes** (from `RegionDetector`) are dropped; small boxes are dropped as noise.  
   - **Artifacts:** `yolo_views.json` is written next to the task JSONs when at least one view is kept.

3. **Downstream wins (what you can improve)**

   | Stage / task | How YOLO helps |
   |--------------|----------------|
   | **Task 2 — Dimensions** | Today often uses the **full page**; with YOLO you can run extraction **per view crop** (or full page + per view) and merge results, so small dimensions in a crowded sheet are easier for the VLM. |
   | **Task 3 — GD&T** | Same idea: GD&T often clusters near a specific view; per-view crops reduce confusion with unrelated geometry. |
   | **Grounding (Stage 2)** | Evidence bboxes stay global; you can **prefer matches inside** the view box that the dimension likely belongs to (needs extending today’s single `drawing_body` hint — see `region_hints_for_grounding()` which maps `dimensions` and `gdt` to one rectangle). |
   | **Annotation (Stage 3)** | Overlays can be **grouped or colored by view id** for human review. |
   | **Task 4 — Full vs crop** | If you re-enable full-page vs crop experiments, YOLO gives **data-driven crops** instead of only fixed percentage presets. |

**What is implemented today (NVIDIA `nvidia_testing` only)**

| Tier | Status |
|------|--------|
| **Tier 1** | **Done** — `yolo_views.json` + `meta["yolo_views"]` on each run when detections remain. |
| **Tier 2** | **Done** — **Task 2 (dimensions)** and **Task 3 (GD&T)** still run on the **full page** first, then **one extra VLM call per YOLO view** on padded crops. Lists are **merged** with deduplication; new rows get `source: "yolo_view"`, `view_index`, and optional `yolo_class`. |
| **Tier 3** | **Not done** — grounding still uses a **single** `drawing_body` hint per category; future work is to bias search per view. |

**Environment / install**

- `pip install -r requirements.txt` (includes `ultralytics`).  
- **`YOLO_VIEW_MODEL`** — optional path to `.pt` weights (absolute or relative to project root). Default: **`my_model.pt`** next to `app.py`.  
- **`YOLO_VIEW_CONF`** — confidence threshold (default `0.25`).  
- **`YOLO_VIEW_ENABLED`** — set to `0` or `false` to turn off YOLO (falls back to full-page-only Tasks 2–3).

**API cost note:** each kept view adds **two** extra NVIDIA calls (dimensions + GD&T). More views → better localization on busy sheets, but higher latency and cost.

**Other extractors**

- `gemma_model.py` and `phi_3.5.py` have their own `process_page` — they do **not** call this YOLO path unless you copy the same Stage 0C + merge pattern there.

#### Mini example (student view) — Stage 0C (YOLO)

Your sheet is **4961×3508** pixels at 300 DPI. YOLO is like a second student who only looks at the **picture** (not the PDF text keywords) and draws rectangles around “view” shapes.

- The raw model might output **3** boxes; one sits mostly on the **title block** → the code **drops** it (orange in `yolo_detection_preview.png`).
- **2** boxes stay → saved in `yolo_views.json` as `bbox_px` (padded for cropping).
- For **Task 2**, the VLM first sees the **whole page** (maybe resized to ~1120 px wide), then sees **two zoomed crops** — one per green box — and new dimensions found only in a crop get tagged `source: "yolo_view"` after merge.

So: **0B = “where is the paperwork?”** · **0C = “where are separate picture windows?”**

---

### Downscale for the VLM (token / image size limits)

```text
[resize] 4961x3508 -> 1120x791
```

**Theory:** Full-page images at 300 DPI are huge. Many VLMs have practical limits on input size and cost. The code **resizes** crops so the longest side aligns with a max (see `MAX_IMAGE_PX` in `nvidia_testing.py`). The **evidence layer stays tied to the full-resolution geometry** for grounding; the model often sees a smaller image for inference.

#### Mini example (student view)

Your crop is **4961×3508**. The log says `4961x3508 -> 1120x791`: the **longest side** is scaled to about **1120** pixels before base64 upload. The VLM “sees” the smaller image, but when grounding finds `12.5`, the code still maps that hit to coordinates on the **original** full-resolution page so boxes line up with `page-image` in the UI.

---

### Unit detection

```text
[unit] Drawing unit detected: MM
```

**Theory:** the script reads **plain text** from the PDF (`extract_plain_text`) and heuristics (`extract_default_unit`) guess whether the drawing is **mm vs inch**, etc. That helps post-process dimensions (e.g., attach “mm” when omitted).

#### Mini example (student view)

The PDF contains a note: `ALL DIMNS ARE IN MM`. The heuristic sets **`default_unit = MM`**. Later the VLM returns a dimension with `"value": 10.0` but `"unit": null`. **Post-processing** can fill `unit: "MM"` with a note like `unit_source: injected_from_drawing_header` so your table is consistent without the model repeating “mm” on every line.

---

## Part 5 — The seven tasks (what each one does)

These are printed as **`[Task 1]` … `[Task 7]`** inside `nvidia_testing.process_page`.

### Task 1 — Title block

```text
[Task 1] Title Block
    -> Primary: crop (title block region)
[resize] ...
```

**What it does:**

1. Crops the **title block region** from the full page image (often bottom-right).
2. Sends that crop (base64 image) to the NVIDIA vision API with a **title block JSON schema prompt**.
3. Expects strict JSON: fields like drawing number, part name, revision, material, scale, etc.

**Student analogy:** zoom into the “label sticker” on the drawing and transcribe it into a form.

#### Mini example (student view)

The pipeline crops the **bottom-right ~40% × ~22%** of the sheet (fractions depend on preset). That crop is sent to the API. The model might return JSON like:

`{"part_number": "PN-441", "revision": "B", "drawn_by": "A.K."}`

That object is **not** grounded yet in Task 1 — grounding happens in Stage 2 — but you can think of Task 1 as **OCR + form filling** for the title block only, so Tasks 2–3 are not distracted by tiny text in the corner.

---

### Task 2 — Dimensions

```text
[Task 2] Dimensions
    -> Controlled prompt
...
[postprocess] Removed non-dimension entry: 'R5 TYP'
```

**What it does:**

1. Uses the **full page** image (subject to resizing rules).
2. VLM extracts a list of **dimensions** (nominal values, tolerances, types).
3. **`postprocess_dimensions`** filters obvious junk (radius callouts mis-read as dimensions, etc.) — your log line is exactly that cleanup.

**Student analogy:** find every number with tolerances on the main view and put them in a table.

#### Mini example (student view)

**Without YOLO:** one VLM call on the full page might return:

`{"dimensions": [{"raw_text": "Ø12 H7", "value": 12, ...}, {"raw_text": "R5 TYP", ...}]}`

**Post-process** drops `R5 TYP` if it is classified as a radius note, not a linear dimension (your log: `Removed non-dimension entry: 'R5 TYP'`).

**With YOLO:** the same merge might add an extra row that only appeared clearly inside **view crop #1**, e.g. a small `3.2` on a detail — it gets `source: "yolo_view"` and `view_index: 0` so you know it came from a zoomed region.

---

### Task 3 — GD&T / PMI

```text
[Task 3] GD&T / PMI
    -> Controlled prompt
```

**What it does:**

Extract **geometric tolerancing** style information: symbols, tolerances, datums (as JSON).

**`postprocess_gdt`** removes entries that are really plain dimensions sneaking into the GD&T list.

#### Mini example (student view)

The VLM might output a frame like `{"gdt": [{"symbol": "position", "tolerance": 0.2, "datums": ["A","B","C"], "raw_text": "0.2 A B C"}]}`. **Post-process** removes bogus rows that are just the number `12` with no symbol — those belong in dimensions, not GD&T. If YOLO ran, a datum-only callout might only be found on **view crop #2** and merge into the same `gdt` list.

---

### Task 4 — Full page vs cropped regions

```text
[Task 4] Full Page vs Cropped Regions (skipped)
[saved] ... task4_fullpage_vs_crop.json
```

In `process_page` this task is **currently skipped** (`skipped: true`, reason about `basic_prompt_disabled`). The file still records metadata so downstream tooling sees a consistent set of task files.

**Original idea (when enabled):** compare accuracy when the model sees **entire sheet** vs **zoomed crops** (title block crop, dimension cluster, etc.). Useful for research; not required for your basic extraction path.

#### Mini example (student view)

Today the saved JSON looks like `{"skipped": true, "skipped_reason": "..."}`. Think of it as a **placeholder page** in a binder: the slot exists so tools that expect **seven** task files do not break. Your real “full vs crop” comparison today is **column A vs B** on the Evaluate page (baseline vs YOLO merged), not Task 4.

---

### Task 5 — Output reliability

```text
[Task 5] Output Reliability
[saved] ... task5_reliability.json
```

**What it does:** `evaluate_output_reliability` scans earlier tasks’ `controlled_prompt` results and computes summary stats:

- how many calls produced **valid JSON**,
- how often **`null`** was used properly vs junk strings,
- aggregated **hallucination check** metadata.

**Student analogy:** a **QA report** on “did the model follow instructions and stay coherent?”

#### Mini example (student view)

Suppose Tasks 1–3 each returned **valid JSON**. Task 5 might report `valid_json_count: 3`, `json_reliability_score: "Good"`, and `hallucination_risk: "low"`. If one task returned broken JSON, the score might drop to **Moderate** or **Weak** — like a teacher checking “did everyone submit homework in the right format?”

---

### Task 6 — BOM / parts list

```text
[Task 6] BOM / Parts List
    [bom] No BOM table detected on this page — skipping VLM call
```

**What it does:**

- If **`has_bom_table`** is false → **no VLM API call**; returns empty BOM list with a skip reason.
- If a BOM is detected → runs **`run_task("bom", ...)`** like other tasks.

**Why this is smart:** calling the VLM on a BOM when there is no table wastes money and invites hallucinated parts.

#### Mini example (student view)

Your log says **no BOM table** → Task 6 returns `{"bom": []}` with **`skipped_reason: no_bom_table_detected`** and **no NVIDIA call**. If the sheet *did* have a table with `SL NO`, `PART NO`, `QTY`, the same task would send the full page (or crop) to the VLM and expect rows like `{"item_no": 1, "part_number": "X", "qty": 2}`.

---

### Task 7 — Drawing notes

```text
[Task 7] Drawing Notes
    -> Controlled prompt
```

Extracts free-form **note callouts** / **general notes** as structured JSON (per prompt design).

#### Mini example (student view)

A numbered block says: `1. REMOVE BURRS` / `2. BREAK SHARP EDGES`. The VLM might return:

`{"notes": [{"text": "REMOVE BURRS", "number": 1}, {"text": "BREAK SHARP EDGES", "number": 2}]}`

Those strings are later **grounded** to the note region Stage 0B found, so the green/blue boxes on `annotated_notes.png` sit over the real text.

---

## Part 6 — After extraction: selection, decontamination, grounding, annotation

These correspond to **Stages 1B, 1C, 2, 3** in `process_page`.

### Stage 1B — Pick the best source per task

```text
[Stage 1B] Selecting best extraction source per task...
```

**Theory:** sometimes multiple strategies could apply (crop vs full, alternate prompt paths stored in task dicts). **`ExtractionSelector`** scores candidates (your log shows lines like `score=256.0`, `jv=True`, `hr=low`) and chooses the **best parsed JSON** backbone for downstream steps.

#### Mini example (student view)

Imagine two draft answers for “dimensions” — one from a **crop**, one from **full page**. The selector assigns **points** (more non-null fields, valid JSON, lower hallucination risk). The winner might be **full page** with `score=305.5`. That chosen parse is what **decontamination** and **grounding** use as the main story (unless a later step replaces with `decontaminated_parsed`).

---

### Stage 1C — Cross-task decontamination

```text
[Stage 1C] Cross-task decontamination...
[decontam] Removed 4 GD&T entries from dimensions: [...]
```

**Theory:** VLMs confuse **dimension strings** with **GD&T** strings. If the same feature appears in both tasks, this stage **removes contaminants** from the wrong bucket so dimensions and GD&T don’t duplicate/conflict.

Your example removed GD&T-like tokens from the **dimensions** task output.

#### Mini example (student view)

The **dimensions** list contains strings like `0.4 A` and `0.2 A B C` that are really **tolerance frames**, not “12 mm length.” Stage 1C **removes** those four entries from dimensions and leaves them for the **GD&T** task JSON only — like sorting flash cards into two piles so each pile has one subject.

---

### Stage 2 — Grounding

```text
[Stage 2] Grounding extracted fields...
[grounding] title_block: 17/17 grounded ...
[grounding] dimensions: 21/25 grounded, 4 suppressed duplicates, 4 total collisions
...
[saved] task1_title_block.json ... task7_notes.json
```

**Theory:** for each field in the parsed JSON, **`GroundingEngine`** aligns the field **value** with entries in the **`EvidenceStore`** (PDF text with bboxes). Results attach under a **`grounding`** key in each task JSON:

- which fields got a **`bbox_px`** on the page,
- confidence / source,
- counts of grounded vs total.

**Collisions / duplicates:** multiple evidence hits may compete; the engine applies suppression rules (your log mentions **duplicates** and **collisions**).

#### Mini example (student view)

The VLM says dimension **`value: 10.5`**. The evidence store has three occurrences of `10.5` on the page. The engine picks the hit whose bbox is **inside the drawing_body hint** and best text match. You get **`bbox_px: [1200, 800, 1280, 820]`** on the 4961-wide image. If two dimensions fight for the same pixel cluster, one may be marked **collision** and skipped in annotation — your log: `21/25 grounded` means **4** did not get a clean unique box.

---

### Stage 2b — Baseline grounding (when YOLO ran)

**Theory:** after the main path merges YOLO crops into Tasks 2–3, the pipeline **re-runs** selector + grounding on the **original full-page-only** dimension and GD&T parses (before merge). That produces **`task2_dimensions_baseline.json`** and **`task3_gdt_baseline.json`** — the same file shape as the main tasks, but reflecting “what full-page VLM alone would ground.”

#### Mini example (student view)

Merged Task 2 might list **29** dimensions (full page + two crops). Baseline Task 2 might list **25** (full page only). Grounding might find **23** boxes for baseline vs **23** merged — differences show **which** extra numbers came from YOLO-only crops. Compare **`annotated_dimensions.png`** in **`annotations_baseline/`** vs **`annotations/`** side by side.

---

### Stage 3 — Direct annotation

```text
[Stage 3] Direct Annotation (from grounded bboxes)...
[annotate_v3] title_block: 17 drawn ...
[annotate_v3] dimensions: 21 drawn, 4 ungrounded, 4 collisions ...
...
[annotate_v3] COMBINED: 42 drawn ...
[saved] summary.json
```

**Theory:** `annotation_engine_v2.run_direct_annotation` draws rectangles and labels using the **grounded bboxes** (not re-searching the image). You get PNGs:

- one per category (`annotated_dimensions.png`, etc.),
- plus a **combined** image (`annotated_all.png` in typical runs).

The Flask UI then fetches these via **`/api/sessions/<id>/artifacts/...`**.

#### Mini example (student view)

Open **`annotated_all.png`**: each rectangle is drawn from **stored** `bbox_px` — the annotator does **not** run YOLO or the VLM again. **Per-category colors** (title block, dimensions, GD&T, notes, …) are defined in `annotation_engine_v2.py`. **`annotated_all_clean.png`** (if present) may hide collision boxes for a cleaner screenshot. On **Evaluate**, the **interactive** overlay uses the same geometry in **normalized** coordinates (0–1) so it lines up with **`/api/drawings/<id>/page-image`**.

---

## Part 7 — Expected outputs (what you should look for on disk)

Under something like:

`outputs/sessions/27/<drawing_results_folder>/dpi_300/`

you should see:

| File | Meaning |
|------|---------|
| `task1_title_block.json` | Title block VLM JSON + `grounding` |
| `yolo_views.json` | YOLO view boxes + `detection_preview_png` filename; uses NVIDIA pipeline + `my_model.pt` |
| `yolo_detection_preview.png` | **Raster image** of the sheet with every YOLO box drawn (yellow outline = raw box, green = padded crop used for VLM; orange = filtered out) |
| `task2_dimensions_baseline.json` | Full-page-VLM-only dimensions + grounding (written when YOLO ran — compare to merged `task2_dimensions.json`) |
| `task3_gdt_baseline.json` | Same for GD&T baseline |
| `task2_dimensions.json` | Dimensions + grounding (**YOLO+VLM merged** when views exist) |
| `task3_gdt.json` | GD&T + grounding (merged when views exist) |
| `task4_fullpage_vs_crop.json` | Placeholder / skipped comparison |
| `task5_reliability.json` | JSON validity + hallucination summary |
| `task6_bom.json` | BOM (empty if skipped) |
| `task7_notes.json` | Notes + grounding |
| `annotations/*.png` | Visual overlays (**flow B** — merged YOLO + VLM when YOLO ran) |
| `annotations_baseline/*.png` | Same layout, **flow A** — full-page VLM only (only when YOLO ran) |
| `summary.json` | High-level rollup for the run |

Higher level: `modules/extractor_bridge.py` also builds combined JSON (`dpi_300_all.json` pattern) and the worker merges multi-model runs into **`session_combined.json`** under the session folder.

---

## Part 8 — What you get in the browser (expected UX)

On **Run Evaluation**, when YOLO view detection runs and keeps at least one box, the **Annotations** card shows **two columns**:

- **A — Full-page VLM only:** interactive overlay + gallery from `annotations_baseline/` (baseline dimensions/GD&T after the same decontamination rules, but **no** merged YOLO crops).
- **B — YOLO + VLM (merged):** interactive overlay + gallery from `annotations/` (primary production path: full-page + per-view VLM merged for Tasks 2 and 3).

If YOLO is off or finds no boxes after filtering, only column **B** appears (single path).

Additionally:

1. **Progress events** — status lines akin to your terminal (task started/finished). Baseline annotations emit `_annotations_baseline`; merged path emits `_annotations` (both converted to artifact URLs in `extractor_bridge.py`).
2. **Artifact thumbnails** — per-column galleries under the two overlays; live session uses saved PNGs from `annotations_baseline/` vs `annotations/`.
3. **Session detail page** — can show merged extraction snapshot (`eval_sessions.extraction_snapshot` in DB) after completion (A/B compare is strongest on **Evaluate** right after extraction).

---

## Part 9 — Theory recap (exam-style)

1. **PDF** stores vector + text + fonts; we use both **raster** (for the VLM’s eyes) and **text geometry** (for anchoring).
2. **VLM** = multimodal transformer conditioned on image + prompt; here prompts force **JSON-only** answers.
3. **Grounding** = alignment problem: map natural-language-like fields to **OCR-evidence boxes**.
4. **Post-processing** = domain rules (units, strip false GD&T, remove bogus dimensions).
5. **Decontamination** = structured conflict resolution between related tasks.

---

## Part 10 — API keys and safety (important)

The NVIDIA pipeline requires an API key. **Prefer environment variables** (see `config.py`: `NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")`). Do **not** commit real API keys to source control. If a key appears in a Python file, rotate it at the provider and load it via `.env` / OS env instead.

---

## Part 11 — Glossary

| Term | Meaning |
|------|---------|
| **DPI** | Dots per inch — raster resolution of the rendered page. |
| **VLM** | Vision-language model — image + text in, text/JSON out. |
| **Grounding** | Linking an extracted field to coordinates on the image/PDF. |
| **Evidence layer** | All PDF text snippets with bounding boxes for search/match. |
| **Region detector** | Heuristic/ML layout split of the sheet into functional zones. |
| **BOM** | Bill of Materials — parts list table. |
| **GD&T** | Geometric Dimensioning & Tolerancing — symbolic tolerances. |
| **PMI** | Product Manufacturing Information — often includes GD&T in MBD context. |

---

## Appendix — Map from log labels to code

| Log section | Primary implementation |
|-------------|------------------------|
| Stage 0A evidence | `coordinate_evidence.build_evidence_store` (imported by `nvidia_testing.py`) |
| Stage 0B regions | `region_detector.RegionDetector` |
| Tasks 1–7 VLM calls | `nvidia_testing.run_task`, `run_title_block_task`, NVIDIA API wrapper |
| Stage 1B selection | `extraction_selector.ExtractionSelector` |
| Stage 1C decontamination | `selector.decontaminate()` |
| Stage 2 grounding | `grounding_engine.GroundingEngine` |
| Stage 3 annotation | `annotation_engine_v2.run_direct_annotation` |
| Flask integration | `routes.py` + `modules/extractor_bridge.py` |

---

*Generated as a teaching document for the AI_tolerance / Engineering VLM evaluator project.*
