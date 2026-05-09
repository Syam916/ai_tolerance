"""
routes.py — All Flask route blueprints
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path

from flask import (
    Blueprint, abort, current_app, jsonify, redirect,
    render_template, request, send_file, send_from_directory, url_for,
)
from werkzeug.utils import secure_filename

from database.models import db, Drawing, EvalSession, EvalResult, RenderedImage
from modules.pdf_renderer import PDFRenderer
from modules.evaluator import EvaluationRunner, ReportBuilder
from modules.extractor_bridge import run_model_extraction
from modules.task_json_merge import merge_session_models

_EXTRACTION_STATE: dict = {}
_EXTRACTION_LOCK = threading.Lock()

# ── Blueprints ─────────────────────────────────────────────────────────────
main_bp = Blueprint("main", __name__)
api_bp = Blueprint("api", __name__, url_prefix="/api")


def _renderer() -> PDFRenderer:
    cfg = current_app.config
    return PDFRenderer(cfg["UPLOAD_FOLDER"], cfg["OUTPUT_FOLDER"])


def _allowed_file(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in current_app.config["ALLOWED_EXTENSIONS"]
    )


# ─────────────────────────────────────────────────────────────────────────────
# Page routes
# ─────────────────────────────────────────────────────────────────────────────

@main_bp.route("/")
def index():
    drawings = Drawing.query.order_by(Drawing.uploaded_at.desc()).all()
    sessions = EvalSession.query.order_by(EvalSession.created_at.desc()).limit(5).all()
    stats = {
        "drawings_total": Drawing.query.count(),
        "sessions_total": EvalSession.query.count(),
        "sessions_done": EvalSession.query.filter_by(status="done").count(),
        "sessions_failed": EvalSession.query.filter_by(status="failed").count(),
        "sessions_running": EvalSession.query.filter_by(status="running").count(),
        "sessions_pending": EvalSession.query.filter_by(status="pending").count(),
    }
    return render_template("index.html", drawings=drawings, sessions=sessions, stats=stats)


@main_bp.route("/upload")
def upload():
    return render_template("upload.html")


@main_bp.route("/drawings/<int:drawing_id>")
def drawing_detail(drawing_id):
    drawing = Drawing.query.get_or_404(drawing_id)
    images = RenderedImage.query.filter_by(drawing_id=drawing_id).all()
    return render_template("drawing_detail.html", drawing=drawing, images=images)


@main_bp.route("/evaluate")
def evaluate():
    drawings = Drawing.query.order_by(Drawing.uploaded_at.desc()).all()
    models = current_app.config["MODELS"]
    tasks = current_app.config["TASKS"]
    task_labels = {k: v["label"] for k, v in tasks.items()}
    task_labels.setdefault("bom", "BOM / Parts List")
    task_labels.setdefault("notes", "Drawing Notes")
    return render_template(
        "evaluate.html",
        drawings=drawings,
        models=models,
        tasks=tasks,
        task_labels=task_labels,
    )


@main_bp.route("/sessions/<int:session_id>")
def session_detail(session_id):
    session = EvalSession.query.get_or_404(session_id)
    results = EvalResult.query.filter_by(session_id=session_id).all()
    results_dicts = [r.to_dict() for r in results]

    builder = ReportBuilder()
    if results_dicts:
        matrix_data = builder.build_matrix(results_dicts)
        observations = builder.build_observations(results_dicts)
        recommendation = builder.build_recommendation(
            matrix_data["ranked_models"], matrix_data["matrix"]
        )
    else:
        matrix_data = {"matrix": {}, "model_totals": {}, "ranked_models": [], "full_vs_crop": {}}
        observations = []
        recommendation = {}

    models_cfg = current_app.config["MODELS"]
    tasks_cfg = current_app.config["TASKS"]

    json_by_task = {}
    for r in results_dicts:
        task_key = r.get("task_key", "unknown")
        json_by_task.setdefault(task_key, []).append({
            "model_key": r.get("model_key"),
            "parsed_json": r.get("parsed_json"),
            "raw_output": r.get("raw_output"),
            "score": r.get("extraction_score"),
            "json_valid": r.get("json_valid"),
        })

    extraction_snapshot = None
    if session.extraction_snapshot:
        try:
            extraction_snapshot = json.loads(session.extraction_snapshot)
        except json.JSONDecodeError:
            extraction_snapshot = None

    task_labels = {k: v["label"] for k, v in current_app.config["TASKS"].items()}
    task_labels.setdefault("bom", "BOM / Parts List")
    task_labels.setdefault("notes", "Drawing Notes")

    return render_template(
        "session_detail.html",
        session=session,
        drawing=session.drawing,
        matrix=matrix_data,
        observations=observations,
        recommendation=recommendation,
        models_cfg=models_cfg,
        tasks_cfg=tasks_cfg,
        results=results_dicts,
        json_by_task=json_by_task,
        extraction_snapshot=extraction_snapshot,
        task_labels=task_labels,
    )


@main_bp.route("/sessions")
def sessions_list():
    sessions = EvalSession.query.order_by(EvalSession.created_at.desc()).all()
    task_labels = {k: v["label"] for k, v in current_app.config["TASKS"].items()}
    task_labels.setdefault("bom", "BOM / Parts List")
    task_labels.setdefault("notes", "Drawing Notes")
    return render_template("sessions.html", sessions=sessions, task_labels=task_labels)


# ─────────────────────────────────────────────────────────────────────────────
# API — Drawings
# ─────────────────────────────────────────────────────────────────────────────

@api_bp.route("/drawings", methods=["GET"])
def list_drawings():
    drawings = Drawing.query.order_by(Drawing.uploaded_at.desc()).all()
    return jsonify([d.to_dict() for d in drawings])


@api_bp.route("/drawings/upload", methods=["POST"])
def upload_drawing():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files["file"]
    description = request.form.get("description", "")

    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if not _allowed_file(file.filename):
        return jsonify({"error": "Only PDF files are allowed"}), 400

    safe_name = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{safe_name}"
    upload_path = Path(current_app.config["UPLOAD_FOLDER"]) / unique_name
    upload_path.parent.mkdir(parents=True, exist_ok=True)
    file.save(str(upload_path))

    renderer = _renderer()
    page_count = renderer.get_page_count(upload_path)

    drawing = Drawing(
        filename=unique_name,
        original_name=safe_name,
        file_path=str(upload_path),
        file_size=upload_path.stat().st_size,
        page_count=page_count,
        description=description,
    )
    db.session.add(drawing)
    db.session.commit()

    return jsonify({"message": "Uploaded successfully", "drawing": drawing.to_dict()}), 201


@api_bp.route("/drawings/<int:drawing_id>/file", methods=["GET"])
def serve_drawing_pdf(drawing_id):
    """Serve the uploaded PDF for inline preview (browser PDF viewer)."""
    drawing = Drawing.query.get_or_404(drawing_id)
    upload_folder = Path(current_app.config["UPLOAD_FOLDER"]).resolve()
    # Reconstruct path from filename to avoid path-resolution mismatches
    path = (upload_folder / drawing.filename).resolve()
    if not path.is_file():
        abort(404)
    try:
        path.relative_to(upload_folder)
    except ValueError:
        abort(403)
    return send_file(
        path,
        mimetype="application/pdf",
        as_attachment=False,
        download_name=drawing.original_name,
    )


@api_bp.route("/drawings/<int:drawing_id>/page-image", methods=["GET"])
def serve_page_image(drawing_id):
    """Render PDF page 0 at 300 DPI and serve as PNG for annotation overlay."""
    drawing = Drawing.query.get_or_404(drawing_id)
    upload_folder = Path(current_app.config["UPLOAD_FOLDER"]).resolve()
    pdf_path = (upload_folder / drawing.filename).resolve()
    if not pdf_path.is_file():
        abort(404)
    renderer = _renderer()
    result = renderer.render_page(str(pdf_path), page_number=0, dpi=300)
    img_path = Path(result["image_path"])
    if not img_path.is_file():
        abort(500)
    return send_file(img_path, mimetype="image/png")


@api_bp.route("/drawings/<int:drawing_id>", methods=["DELETE"])
def delete_drawing(drawing_id):
    drawing = Drawing.query.get_or_404(drawing_id)
    try:
        if Path(drawing.file_path).exists():
            os.remove(drawing.file_path)
    except Exception:
        pass
    db.session.delete(drawing)
    db.session.commit()
    return jsonify({"message": "Deleted"})


@api_bp.route("/drawings/<int:drawing_id>/render", methods=["POST"])
def render_drawing(drawing_id):
    """Render a drawing at specified DPI(s) and optionally crop regions."""
    drawing = Drawing.query.get_or_404(drawing_id)
    data = request.get_json() or {}
    dpis = data.get("dpis", [300])
    page = data.get("page", 0)

    renderer = _renderer()
    created = []

    for dpi in dpis:
        result = renderer.render_page(drawing.file_path, page_number=page, dpi=dpi)

        # Save to DB
        img = RenderedImage(
            drawing_id=drawing_id,
            page_number=page,
            dpi=dpi,
            image_path=result["image_path"],
            width=result["width"],
            height=result["height"],
            is_cropped=False,
        )
        db.session.add(img)
        db.session.flush()  # get ID before commit

        # Crop all standard regions
        for region_name in PDFRenderer.CROP_REGIONS:
            crop_result = renderer.crop_region(result["image_path"], region_name)
            crop_img = RenderedImage(
                drawing_id=drawing_id,
                page_number=page,
                dpi=dpi,
                image_path=crop_result["image_path"],
                width=crop_result["width"],
                height=crop_result["height"],
                is_cropped=True,
                crop_region=region_name,
                crop_coords=crop_result["crop_coords"],
            )
            db.session.add(crop_img)

        created.append(result)

    db.session.commit()
    return jsonify({"message": "Rendered", "images": created})


# ─────────────────────────────────────────────────────────────────────────────
# API — Sessions
# ─────────────────────────────────────────────────────────────────────────────

@api_bp.route("/sessions", methods=["POST"])
def create_session():
    data = request.get_json() or {}
    required = ["drawing_id", "name", "selected_models", "selected_tasks"]
    for field in required:
        if field not in data:
            return jsonify({"error": f"Missing field: {field}"}), 400

    use_yolo = bool(data.get("use_yolo_flow"))
    session = EvalSession(
        name=data["name"],
        drawing_id=data["drawing_id"],
        selected_models=json.dumps(data["selected_models"]),
        selected_tasks=json.dumps(data["selected_tasks"]),
        dpi_modes="auto",
        input_modes=json.dumps({"yolo_flow": use_yolo}),
        status="pending",
    )
    db.session.add(session)
    db.session.commit()

    return jsonify({"message": "Session created", "session": session.to_dict()}), 201


def _extraction_table_rows(events: list) -> list:
    labels = {k: v["label"] for k, v in current_app.config["TASKS"].items()}
    labels.setdefault("bom", "BOM / Parts List")
    labels.setdefault("notes", "Drawing Notes")
    rows = []
    for e in events:
        if e.get("type") != "task":
            continue
        tk = e.get("task_key") or ""
        if tk.startswith("_"):
            continue
        rows.append({
            "model_label": e.get("model_label"),
            "task_key": tk,
            "task_label": labels.get(tk, tk),
            "status": e.get("status", "—"),
        })
    return rows


def _run_extractor_worker(app, session_id: int) -> None:
    with app.app_context():
        session = EvalSession.query.get(session_id)
        if not session:
            return
        drawing = Drawing.query.get(session.drawing_id)
        if not drawing:
            with _EXTRACTION_LOCK:
                _EXTRACTION_STATE[session_id] = {
                    "status": "failed",
                    "events": [],
                    "merged_json": None,
                    "table": None,
                    "error": "Drawing not found",
                }
            return

        upload_folder = Path(current_app.config["UPLOAD_FOLDER"]).resolve()
        pdf_path = str((upload_folder / drawing.filename).resolve())
        output_root = Path(current_app.config["OUTPUT_FOLDER"]) / "sessions" / str(session_id)
        output_root.mkdir(parents=True, exist_ok=True)

        models_cfg = current_app.config["MODELS"]
        drawing_stem = Path(drawing.original_name).stem
        selected_models = json.loads(session.selected_models or "[]")
        dpi = 300
        yolo_flow = False
        try:
            im = json.loads(session.input_modes or "{}")
            if isinstance(im, dict):
                yolo_flow = bool(im.get("yolo_flow"))
        except json.JSONDecodeError:
            pass

        merged_blocks = []

        def progress_cb(evt: dict) -> None:
            with _EXTRACTION_LOCK:
                st = _EXTRACTION_STATE.setdefault(
                    session_id, {"status": "running", "events": []}
                )
                st.setdefault("events", []).append(evt)

        try:
            session.status = "running"
            db.session.commit()

            for mk in selected_models:
                if mk not in models_cfg:
                    raise ValueError(f"Unknown model: {mk}")
                label = models_cfg[mk]["label"]
                block = run_model_extraction(
                    model_key=mk,
                    model_label=label,
                    pdf_path=pdf_path,
                    drawing_stem=drawing_stem,
                    session_id=session_id,
                    dpi=dpi,
                    output_root=output_root,
                    progress_callback=progress_cb,
                    yolo_flow=yolo_flow,
                )
                merged_blocks.append(block)

            final = merge_session_models(merged_blocks, session_id, dpi)
            combined_path = output_root / "session_combined.json"
            with open(combined_path, "w", encoding="utf-8") as f:
                json.dump(final, f, indent=2, ensure_ascii=False)
            final["_saved_path"] = str(combined_path.resolve())

            with _EXTRACTION_LOCK:
                ev = _EXTRACTION_STATE.get(session_id, {}).get("events", [])
                _EXTRACTION_STATE[session_id] = {
                    "status": "done",
                    "events": ev,
                    "merged_json": final,
                    "table": _extraction_table_rows(ev),
                    "error": None,
                }

            session.status = "done"
            session.completed_at = datetime.utcnow()
            session.extraction_snapshot = json.dumps(
                {
                    "version": 1,
                    "dpi": dpi,
                    "events": ev,
                    "merged_json": final,
                    "table": _extraction_table_rows(ev),
                    "error": None,
                },
                default=str,
            )
            db.session.commit()

        except Exception as e:
            session.status = "failed"
            with _EXTRACTION_LOCK:
                ev = _EXTRACTION_STATE.get(session_id, {}).get("events", [])
                st = {
                    "status": "failed",
                    "events": ev,
                    "merged_json": None,
                    "table": _extraction_table_rows(ev),
                    "error": str(e),
                }
                _EXTRACTION_STATE[session_id] = st
            session.extraction_snapshot = json.dumps(
                {
                    "version": 1,
                    "dpi": dpi,
                    "events": ev,
                    "merged_json": None,
                    "table": _extraction_table_rows(ev),
                    "error": str(e),
                },
                default=str,
            )
            db.session.commit()


@api_bp.route("/sessions/<int:session_id>/run-extractor", methods=["POST"])
def run_session_extractor(session_id):
    """Run gemma_model / phi_3.5 / nvidia_testing pipelines at 300 DPI with live progress."""
    session = EvalSession.query.get_or_404(session_id)
    with _EXTRACTION_LOCK:
        prev = _EXTRACTION_STATE.get(session_id, {})
        if prev.get("status") == "running":
            return jsonify({"error": "Extraction already running for this session"}), 409
        _EXTRACTION_STATE[session_id] = {
            "status": "running",
            "events": [],
            "merged_json": None,
            "table": None,
            "error": None,
        }

    app = current_app._get_current_object()
    t = threading.Thread(target=_run_extractor_worker, args=(app, session_id), daemon=True)
    t.start()
    return jsonify({"message": "Extraction started", "session_id": session_id}), 202


@api_bp.route("/sessions/<int:session_id>/extraction-progress", methods=["GET"])
def extraction_progress(session_id):
    """Poll extraction events, merged JSON (when done), and status table."""
    since = int(request.args.get("since", 0))
    with _EXTRACTION_LOCK:
        st = _EXTRACTION_STATE.get(session_id)
        if st:
            ev = st.get("events", [])
            chunk = ev[since:]
            return jsonify({
                "status": st.get("status", "idle"),
                "events": chunk,
                "since": since,
                "next": since + len(chunk),
                "merged_json": st.get("merged_json"),
                "table": st.get("table"),
                "error": st.get("error"),
            })

    sess = EvalSession.query.get(session_id)
    if sess and sess.extraction_snapshot:
        try:
            snap = json.loads(sess.extraction_snapshot)
        except json.JSONDecodeError:
            snap = {}
        ev = snap.get("events", [])
        chunk = ev[since:]
        return jsonify({
            "status": sess.status,
            "events": chunk,
            "since": since,
            "next": since + len(chunk),
            "merged_json": snap.get("merged_json"),
            "table": snap.get("table"),
            "error": snap.get("error"),
        })

    return jsonify({
        "status": "idle",
        "events": [],
        "since": since,
        "next": since,
        "merged_json": None,
        "table": None,
        "error": None,
    })


@api_bp.route("/sessions/<int:session_id>/extraction-snapshot", methods=["GET"])
def get_extraction_snapshot(session_id):
    """Return saved extraction JSON for export / offline use."""
    sess = EvalSession.query.get_or_404(session_id)
    if not sess.extraction_snapshot:
        return jsonify({"error": "No extraction data saved for this session"}), 404
    try:
        snap = json.loads(sess.extraction_snapshot)
    except json.JSONDecodeError:
        return jsonify({"error": "Invalid extraction snapshot"}), 500
    return jsonify(
        {
            "session_id": sess.id,
            "session_name": sess.name,
            "session_status": sess.status,
            "snapshot": snap,
        }
    )


@api_bp.route("/sessions/<int:session_id>/artifacts/<path:rel_path>", methods=["GET"])
def serve_session_artifact(session_id, rel_path):
    """Serve saved session artifacts (annotated images, combined JSON, etc.)."""
    session = EvalSession.query.get_or_404(session_id)
    output_root = Path(current_app.config["OUTPUT_FOLDER"]).resolve() / "sessions" / str(session.id)
    target = (output_root / rel_path).resolve()
    if not target.is_file():
        abort(404)
    try:
        target.relative_to(output_root)
    except ValueError:
        abort(403)
    return send_from_directory(str(target.parent), target.name)


@api_bp.route("/sessions/<int:session_id>/run", methods=["POST"])
def run_session(session_id):
    """Start evaluation for a session (synchronous for small runs)."""
    session = EvalSession.query.get_or_404(session_id)
    drawing = Drawing.query.get(session.drawing_id)

    if not drawing:
        return jsonify({"error": "Drawing not found"}), 404

    session.status = "running"
    db.session.commit()

    # Build image path map from rendered images in DB
    images = RenderedImage.query.filter_by(drawing_id=drawing.id).all()
    image_paths = {}
    for img in images:
        if img.is_cropped:
            key = f"{img.crop_region}_{img.dpi}"
        else:
            key = f"full_{img.dpi}"
        image_paths[key] = img.image_path

    # If no renders exist, render now (single default render)
    if not image_paths:
        renderer = _renderer()
        result = renderer.render_page(drawing.file_path, dpi=300)
        image_paths["full_300"] = result["image_path"]

    runner = EvaluationRunner(current_app.config)
    session_config = {
        "selected_models": json.loads(session.selected_models or "[]"),
        "selected_tasks": json.loads(session.selected_tasks or "[]"),
        "dpi": 300,
    }

    try:
        results = runner.run_session(session_config, image_paths)

        for r in results:
            eval_result = EvalResult(
                session_id=session_id,
                **r,
            )
            db.session.add(eval_result)

        session.status = "done"
        session.completed_at = datetime.utcnow()
        db.session.commit()

        return jsonify({"message": "Evaluation complete", "result_count": len(results)})

    except Exception as e:
        session.status = "failed"
        db.session.commit()
        return jsonify({"error": str(e)}), 500


@api_bp.route("/sessions/<int:session_id>/results", methods=["GET"])
def get_session_results(session_id):
    results = EvalResult.query.filter_by(session_id=session_id).all()
    builder = ReportBuilder()
    results_dicts = [r.to_dict() for r in results]
    matrix = builder.build_matrix(results_dicts)
    observations = builder.build_observations(results_dicts)
    recommendation = builder.build_recommendation(matrix["ranked_models"], matrix["matrix"])

    return jsonify({
        "results": results_dicts,
        "matrix": matrix,
        "observations": observations,
        "recommendation": recommendation,
    })


@api_bp.route("/sessions/<int:session_id>/result/<int:result_id>", methods=["PATCH"])
def update_result(session_id, result_id):
    """Manually update score/notes for a result (human-in-the-loop correction)."""
    result = EvalResult.query.filter_by(id=result_id, session_id=session_id).first_or_404()
    data = request.get_json() or {}

    if "extraction_score" in data:
        result.extraction_score = data["extraction_score"]
    if "notes" in data:
        result.notes = data["notes"]
    if "failure_types" in data:
        result.failure_types = json.dumps(data["failure_types"])

    db.session.commit()
    return jsonify({"message": "Updated", "result": result.to_dict()})


# ─────────────────────────────────────────────────────────────────────────────
# API — Config / Health
# ─────────────────────────────────────────────────────────────────────────────

@api_bp.route("/config/models", methods=["GET"])
def get_models():
    return jsonify(current_app.config["MODELS"])


@api_bp.route("/config/tasks", methods=["GET"])
def get_tasks():
    return jsonify(current_app.config["TASKS"])


@api_bp.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "timestamp": datetime.utcnow().isoformat()})


# ─────────────────────────────────────────────────────────────────────────────
# API — Quick single inference (for live testing)
# ─────────────────────────────────────────────────────────────────────────────

@api_bp.route("/infer", methods=["POST"])
def single_infer():
    """
    Run a quick single inference without creating a full session.
    Useful for UI testing and prompt experimentation.
    Body: { drawing_id, image_id, model_key, task_key, prompt_style, input_mode }
    """
    data = request.get_json() or {}
    required = ["drawing_id", "model_key", "task_key"]
    for f in required:
        if f not in data:
            return jsonify({"error": f"Missing: {f}"}), 400

    image_id = data.get("image_id")
    if image_id:
        img_obj = RenderedImage.query.get(image_id)
        if not img_obj:
            return jsonify({"error": "RenderedImage not found"}), 404
        image_path = img_obj.image_path
        dpi = img_obj.dpi
        input_mode = "crop" if img_obj.is_cropped else "full"
        crop_region = img_obj.crop_region
    else:
        # Render on the fly at 300 DPI
        drawing = Drawing.query.get_or_404(data["drawing_id"])
        renderer = _renderer()
        result = renderer.render_page(drawing.file_path, dpi=300)
        image_path = result["image_path"]
        dpi = 300
        input_mode = "full"
        crop_region = None

    runner = EvaluationRunner(current_app.config)
    result = runner.run_single(
        model_key=data["model_key"],
        task_key=data["task_key"],
        image_path=image_path,
        prompt_style=data.get("prompt_style", "controlled"),
        input_mode=input_mode,
        crop_region=crop_region,
        dpi=dpi,
    )

    return jsonify(result)


# ─────────────────────────────────────────────────────────────────────────────
# HYBRID ANNOTATION PIPELINE  (new)
# ─────────────────────────────────────────────────────────────────────────────

_ANNOTATE_STATE: dict = {}   # job_id → {status, progress, result, error}
_ANNOTATE_LOCK = threading.Lock()


@main_bp.route("/annotate")
def annotate_page():
    """Web page: select drawing + model and run hybrid annotation pipeline."""
    drawings = Drawing.query.order_by(Drawing.uploaded_at.desc()).all()
    models = current_app.config.get("MODELS", {})
    return render_template("extract_annotate.html", drawings=drawings, models=models)


@api_bp.route("/annotate/<int:drawing_id>", methods=["POST"])
def run_annotation(drawing_id):
    """
    POST body (JSON, optional):
      { "model_key": "nvidia_llama90b_vision", "dpi": 300,
        "use_vlm": true, "use_yolo": true, "page_index": 0 }
    Returns: { "job_id": "...", "status": "running" }
    """
    drawing = Drawing.query.get_or_404(drawing_id)
    data = request.get_json() or {}

    model_key   = data.get("model_key", "nvidia_llama90b_vision")
    dpi         = int(data.get("dpi", 300))
    use_vlm     = bool(data.get("use_vlm", True))
    use_yolo    = bool(data.get("use_yolo", True))
    page_index  = int(data.get("page_index", 0))

    # Capture values before spawning thread (avoid app context issues)
    pdf_path    = drawing.file_path
    drawing_name = drawing.original_name
    output_folder = current_app.config["OUTPUT_FOLDER"]
    app_config  = dict(current_app.config)  # Capture config dict

    job_id = str(uuid.uuid4())
    output_dir = Path(output_folder) / "annotations" / job_id
    output_dir.mkdir(parents=True, exist_ok=True)

    with _ANNOTATE_LOCK:
        _ANNOTATE_STATE[job_id] = {
            "status": "running",
            "progress": [],
            "result": None,
            "error": None,
            "drawing_id": drawing_id,
            "drawing_name": drawing_name,
        }

    def _run():
        try:
            from modules.hybrid_pipeline import HybridExtractionPipeline

            def _cb(evt):
                with _ANNOTATE_LOCK:
                    _ANNOTATE_STATE[job_id]["progress"].append(evt)

            pipeline = HybridExtractionPipeline(
                app_config=app_config,
                model_key=model_key,
                dpi=dpi,
                use_vlm=use_vlm,
                use_yolo=use_yolo,
                progress_callback=_cb,
            )
            result = pipeline.process(
                pdf_path=pdf_path,
                output_dir=str(output_dir),
                page_index=page_index,
            )
            with _ANNOTATE_LOCK:
                _ANNOTATE_STATE[job_id]["status"] = "done"
                _ANNOTATE_STATE[job_id]["result"] = result
        except Exception as exc:
            with _ANNOTATE_LOCK:
                _ANNOTATE_STATE[job_id]["status"] = "failed"
                _ANNOTATE_STATE[job_id]["error"] = str(exc)

    t = threading.Thread(target=_run, daemon=True)
    t.start()

    return jsonify({"job_id": job_id, "status": "running"})


@api_bp.route("/annotate/status/<job_id>")
def annotation_status(job_id):
    """Poll job progress."""
    with _ANNOTATE_LOCK:
        state = _ANNOTATE_STATE.get(job_id)
    if not state:
        return jsonify({"error": "Job not found"}), 404
    return jsonify({
        "job_id":       job_id,
        "status":       state["status"],
        "progress":     state["progress"],
        "result":       state.get("result"),
        "error":        state.get("error"),
        "drawing_id":   state.get("drawing_id"),
        "drawing_name": state.get("drawing_name"),
    })


@api_bp.route("/annotate/download/<job_id>/<file_type>")
def annotation_download(job_id, file_type):
    """
    file_type: pdf | png | json
    Download one of the output files for a completed job.
    """
    with _ANNOTATE_LOCK:
        state = _ANNOTATE_STATE.get(job_id)
    if not state or state["status"] != "done":
        return jsonify({"error": "Job not ready"}), 404

    result = state.get("result", {})
    path_map = {
        "pdf":  result.get("annotated_pdf"),
        "png":  result.get("preview_png"),
        "json": result.get("json_file"),
    }
    file_path = path_map.get(file_type)
    if not file_path or not Path(file_path).exists():
        return jsonify({"error": "File not found"}), 404

    return send_file(
        file_path,
        as_attachment=True,
        download_name=Path(file_path).name,
    )
