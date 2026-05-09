"""
database/models.py — SQLAlchemy ORM models
"""
from datetime import datetime
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class Drawing(db.Model):
    """Uploaded engineering drawing PDF."""
    __tablename__ = "drawings"

    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    original_name = db.Column(db.String(255), nullable=False)
    file_path = db.Column(db.String(512), nullable=False)
    file_size = db.Column(db.Integer)
    page_count = db.Column(db.Integer, default=1)
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)
    description = db.Column(db.Text)

    # Relationships
    sessions = db.relationship("EvalSession", backref="drawing", lazy=True, cascade="all, delete-orphan")
    rendered_images = db.relationship("RenderedImage", backref="drawing", lazy=True, cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "filename": self.filename,
            "original_name": self.original_name,
            "file_size": self.file_size,
            "page_count": self.page_count,
            "uploaded_at": self.uploaded_at.isoformat(),
            "description": self.description,
        }


class RenderedImage(db.Model):
    """PDF page rendered at a specific DPI."""
    __tablename__ = "rendered_images"

    id = db.Column(db.Integer, primary_key=True)
    drawing_id = db.Column(db.Integer, db.ForeignKey("drawings.id"), nullable=False)
    page_number = db.Column(db.Integer, default=1)
    dpi = db.Column(db.Integer, nullable=False)          # 300 or 600
    image_path = db.Column(db.String(512), nullable=False)
    width = db.Column(db.Integer)
    height = db.Column(db.Integer)
    is_cropped = db.Column(db.Boolean, default=False)
    crop_region = db.Column(db.String(100))              # "title_block", "dimension_cluster", "gdt_region"
    crop_coords = db.Column(db.String(100))              # "x1,y1,x2,y2"
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "drawing_id": self.drawing_id,
            "page_number": self.page_number,
            "dpi": self.dpi,
            "image_path": self.image_path,
            "width": self.width,
            "height": self.height,
            "is_cropped": self.is_cropped,
            "crop_region": self.crop_region,
        }


class EvalSession(db.Model):
    """A single evaluation run across models/tasks."""
    __tablename__ = "eval_sessions"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(255), nullable=False)
    drawing_id = db.Column(db.Integer, db.ForeignKey("drawings.id"), nullable=False)
    selected_models = db.Column(db.Text)      # JSON list of model keys
    selected_tasks = db.Column(db.Text)       # JSON list of task keys
    dpi_modes = db.Column(db.String(50))      # "300", "600", "both"
    input_modes = db.Column(db.String(50))    # "full", "crop", "both"
    status = db.Column(db.String(50), default="pending")  # pending / running / done / failed
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    completed_at = db.Column(db.DateTime)

    # Relationships
    results = db.relationship("EvalResult", backref="session", lazy=True, cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "drawing_id": self.drawing_id,
            "selected_models": self.selected_models,
            "selected_tasks": self.selected_tasks,
            "dpi_modes": self.dpi_modes,
            "input_modes": self.input_modes,
            "status": self.status,
            "created_at": self.created_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


class EvalResult(db.Model):
    """Result of one model + task + mode combination."""
    __tablename__ = "eval_results"

    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey("eval_sessions.id"), nullable=False)
    model_key = db.Column(db.String(100), nullable=False)
    task_key = db.Column(db.String(100), nullable=False)
    dpi = db.Column(db.Integer)
    input_mode = db.Column(db.String(20))     # "full" | "crop"
    crop_region = db.Column(db.String(50))    # "title_block" | "dimension_cluster" | "gdt_region"
    prompt_style = db.Column(db.String(20))   # "basic" | "controlled"

    # Raw model output
    raw_output = db.Column(db.Text)
    parsed_json = db.Column(db.Text)          # Successfully parsed JSON (if any)

    # Scoring
    extraction_score = db.Column(db.String(20))   # good / moderate / weak / failed
    json_valid = db.Column(db.Boolean)
    fields_correct = db.Column(db.Integer, default=0)
    fields_total = db.Column(db.Integer, default=0)
    latency_ms = db.Column(db.Integer)

    # Failure analysis
    failure_types = db.Column(db.Text)        # JSON list of failure type strings
    notes = db.Column(db.Text)

    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "session_id": self.session_id,
            "model_key": self.model_key,
            "task_key": self.task_key,
            "dpi": self.dpi,
            "input_mode": self.input_mode,
            "crop_region": self.crop_region,
            "prompt_style": self.prompt_style,
            "raw_output": self.raw_output,
            "parsed_json": self.parsed_json,
            "extraction_score": self.extraction_score,
            "json_valid": self.json_valid,
            "fields_correct": self.fields_correct,
            "fields_total": self.fields_total,
            "latency_ms": self.latency_ms,
            "failure_types": self.failure_types,
            "notes": self.notes,
            "created_at": self.created_at.isoformat(),
        }
