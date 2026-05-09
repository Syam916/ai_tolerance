# VLM Engineering Drawing Evaluator

A Flask web application to systematically evaluate Vision Language Models (VLMs) for extracting structured data from engineering drawing PDFs.

---

## Project Structure

```
engineering-vlm-eval/
├── app.py                          # Flask app factory (entry point)
├── config.py                       # All configuration (models, tasks, scoring)
├── routes.py                       # All Flask routes (page + REST API)
├── cli.py                          # Flask CLI commands
├── requirements.txt
├── .env.example                    # Copy to .env and fill in API keys
│
├── database/
│   ├── __init__.py
│   └── models.py                   # SQLAlchemy ORM: Drawing, Session, Result
│
├── modules/
│   ├── __init__.py
│   ├── pdf_renderer.py             # PDF → PNG rendering (300/600 DPI) + cropping
│   ├── template_filters.py         # Custom Jinja2 filters
│   ├── models/
│   │   └── __init__.py             # VLM adapters (GPT-4o, Mistral, Gemma, Phi, LLaVA)
│   ├── prompts/
│   │   └── __init__.py             # Prompt templates (basic + controlled) for all tasks
│   └── evaluator/
│       └── __init__.py             # EvaluationRunner + ReportBuilder + scoring logic
│
├── templates/
│   ├── base.html                   # Base layout with sidebar nav
│   ├── index.html                  # Dashboard
│   ├── upload.html                 # Drawing upload
│   ├── evaluate.html               # Session configuration + run
│   ├── session_detail.html         # Results matrix + observations + recommendation
│   ├── sessions.html               # All sessions list
│   └── drawing_detail.html         # Per-drawing viewer + render trigger
│
├── static/
│   ├── css/style.css               # Full design system (dark industrial theme)
│   └── js/main.js                  # Shared UI utilities
│
├── uploads/                        # PDF storage (auto-created)
├── outputs/                        # Rendered images (auto-created)
│   └── rendered/
└── database/
    └── eval.db                     # SQLite DB (auto-created)
```

---

## Quick Start

### 1. Clone and set up environment

```bash
git clone <repo>
cd engineering-vlm-eval

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env with your keys:
#   OPENAI_API_KEY, MISTRAL_API_KEY, GOOGLE_API_KEY
```

### 3. Set up local models (optional)

For Phi-3.5 Vision and LLaVA-NeXT (run locally via Ollama):

```bash
# Install Ollama: https://ollama.com
ollama serve
ollama pull phi3.5-vision
ollama pull llava:13b
```

### 4. Run the app

```bash
flask run --port 5000
# or:
python app.py
```

Open http://localhost:5000

---

## Workflow

### Step 1 — Upload Drawings
- Go to **Upload Drawings**
- Upload 3–5 engineering PDF drawings
- Recommended: drawings covering title blocks, dimensions, tolerances, GD&T callouts

### Step 2 — Run Evaluation
- Go to **Run Evaluation**
- Name your session (e.g. `Day1_GemmaVsPhi_ShaftDrawing`)
- Select drawing, models, tasks
- Choose DPI (300/600/both) and input mode (full/crop/both)
- Click **▷ Start Evaluation**

### Step 3 — Review Results
- Go to **Sessions & Reports** → click your session
- View the **Model × Task Comparison Matrix**
- Review **Full Page vs Cropped** performance comparison
- Inspect **Detailed Observations** with per-run JSON outputs
- Read the **Day 1 Recommendation** (ranked models + risks + next steps)

---

## Models

| Model | Provider | Type | Category |
|-------|----------|------|----------|
| Gemma 3 Vision | Google AI Studio | API | Primary |
| Microsoft Phi-3.5 Vision | Ollama (local) | Local | Primary |
| Mistral Pixtral | Mistral API | API | Primary |
| LLaVA-NeXT | Ollama (local) | Local | Optional |
| GPT-4o Vision | OpenAI / Azure | API | Optional |

---

## Tasks

| Task | Description |
|------|-------------|
| Title Block Extraction | Part #, Drawing #, Revision, Material, Units, Scale, Sheet |
| Dimension & Tolerance | 5–10 dimensions with nominal, tolerance, unit, type |
| GD&T / PMI Extraction | Feature control frames, symbols, datum references |
| Full Page vs Cropped | Side-by-side comparison of input modes |
| Structured Output Reliability | JSON validity, null handling, field consistency |

---

## Scoring

| Score | Meaning |
|-------|---------|
| **Good** | ≥85% fields correct, valid JSON, tolerances captured |
| **Moderate** | 60–84% fields correct, minor gaps |
| **Weak** | 1–59% fields correct, significant gaps |
| **Failed** | Invalid JSON or no output |

---

## Failure Types Classified

- `symbol_misread` — GD&T symbol substituted or wrong
- `numeric_misread` — Wrong number extracted
- `tolerance_omitted` — Tolerance not captured
- `field_missing` — Expected field absent
- `json_invalid` — Output not parseable as JSON
- `wrong_field_name` — Field name mismatch with schema
- `hallucinated_value` — Value not present in drawing
- `unit_wrong` — Wrong unit (mm vs inch)
- `datum_misread` — Wrong datum reference
- `null_not_used` — Used "" or "N/A" instead of null
- `truncated_output` — Output cut off

---

## CLI Commands

```bash
flask init-db              # Initialize database
flask seed-demo            # Insert demo session for UI testing
flask list-drawings        # List uploaded drawings
flask check-models         # Check model connectivity/API keys
flask run-eval <id>        # Run evaluation for session ID
flask export-results <id>  # Export session results to JSON
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/drawings` | List all drawings |
| POST | `/api/drawings/upload` | Upload a PDF |
| DELETE | `/api/drawings/<id>` | Delete a drawing |
| POST | `/api/drawings/<id>/render` | Render PDF to images |
| POST | `/api/sessions` | Create evaluation session |
| POST | `/api/sessions/<id>/run` | Run evaluation |
| GET | `/api/sessions/<id>/results` | Get results + matrix |
| PATCH | `/api/sessions/<id>/result/<rid>` | Update score/notes |
| POST | `/api/infer` | Quick single inference |
| GET | `/api/health` | Health check |

---

## Extending

### Add a new model

1. Create an adapter in `modules/models/__init__.py` extending `BaseVLMAdapter`
2. Register it in `_ADAPTER_MAP`
3. Add its config entry to `MODELS` in `config.py`

### Add a new task

1. Add prompt templates to `modules/prompts/__init__.py`
2. Register in the `PROMPTS` dict
3. Add scoring logic in `modules/evaluator/__init__.py`
4. Add config entry to `TASKS` in `config.py`

---

## POC Scope

This application covers the **Day 1 POC** scope defined in the evaluation plan:

- ✅ 3–5 drawing PDF upload and rendering at 300/600 DPI
- ✅ 5 models tested (3 primary + 2 optional)
- ✅ 5 extraction tasks with basic + controlled prompts
- ✅ Full page vs cropped region comparison (3 crop zones)
- ✅ JSON validity and structured output reliability analysis
- ✅ Automatic scoring (Good / Moderate / Weak / Failed)
- ✅ Failure type classification (11 categories)
- ✅ Model comparison matrix
- ✅ Day 1 recommendation with ranked model list and risk notes
- ✅ JSON sample viewer per result
