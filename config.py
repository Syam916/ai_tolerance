"""
config.py — Central configuration for Engineering VLM Evaluator
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "database" / "eval.db"
DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def _resolve_database_uri() -> str:
    """Return a safe SQLAlchemy URI, resolving relative sqlite paths to absolute."""
    uri = os.getenv("DATABASE_URL", "")
    if not uri:
        return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"

    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        relative_path = uri.replace("sqlite:///", "", 1)
        absolute_path = (BASE_DIR / relative_path).resolve()
        absolute_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{absolute_path.as_posix()}"

    return uri


class Config:
    # ── Flask ──────────────────────────────────────────────────────────────
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-in-prod")
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"

    # ── Database ───────────────────────────────────────────────────────────
    SQLALCHEMY_DATABASE_URI = _resolve_database_uri()
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # ── File Uploads ───────────────────────────────────────────────────────
    UPLOAD_FOLDER = BASE_DIR / "uploads"
    OUTPUT_FOLDER = BASE_DIR / "outputs"
    ALLOWED_EXTENSIONS = {"pdf"}
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB

    # ── PDF Rendering ──────────────────────────────────────────────────────
    DPI_LOW = 300
    DPI_HIGH = 600
    IMAGE_FORMAT = "PNG"

    # ── Model API Keys ─────────────────────────────────────────────────────
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
    AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")

    MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")    # Gemma via Google AI Studio
    NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")

    # ── Ollama (local) ─────────────────────────────────────────────────────
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    # ── Celery / Redis ─────────────────────────────────────────────────────
    CELERY_BROKER_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    CELERY_RESULT_BACKEND = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    # ── Models Registry ────────────────────────────────────────────────────
    MODELS = {
        "gemma3_vision": {
            "label": "Gemma 3 Vision",
            "provider": "google",
            "type": "api",
            "model_id": "gemma-3-27b-it",
            "enabled": True,
            "category": "primary",
        },
        "phi35_vision": {
            "label": "Microsoft Phi-3.5 Vision",
            "provider": "ollama",
            "type": "local",
            "model_id": "phi3.5-vision",
            "enabled": True,
            "category": "primary",
        },
        "nvidia_llama90b_vision": {
            "label": "NVIDIA Llama 3.2 90B Vision",
            "provider": "nvidia",
            "type": "api",
            "model_id": "meta/llama-3.2-90b-vision-instruct",
            "enabled": True,
            "category": "optional",
        },
    }

    # ── Tasks Registry ─────────────────────────────────────────────────────
    TASKS = {
        "title_block": {
            "label": "Title Block Extraction",
            "description": "Extract part number, drawing number, revision, material, units, scale, sheet.",
        },
        "dimensions": {
            "label": "Dimension & Tolerance Extraction",
            "description": "Extract 5–10 dimensions with nominal value, tolerance, unit, type.",
        },
        "gdt_pmi": {
            "label": "GD&T / PMI Extraction",
            "description": "Extract GD&T symbols, tolerances, datum references.",
        },
        "full_vs_crop": {
            "label": "Full Page vs Cropped Region",
            "description": "Compare performance on full-page vs cropped input.",
        },
        "output_reliability": {
            "label": "Structured Output Reliability",
            "description": "Validate JSON consistency, field names, null handling.",
        },
    }

    # ── Scoring Levels ─────────────────────────────────────────────────────
    SCORE_LEVELS = {
        "good": {"label": "Good", "color": "#22c55e", "weight": 3},
        "moderate": {"label": "Moderate", "color": "#f59e0b", "weight": 2},
        "weak": {"label": "Weak", "color": "#f97316", "weight": 1},
        "failed": {"label": "Failed", "color": "#ef4444", "weight": 0},
    }
