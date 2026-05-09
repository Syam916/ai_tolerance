"""
app.py — Main Flask application factory
"""
from __future__ import annotations

import os
from pathlib import Path

from flask import Flask
from flask_cors import CORS

from config import Config
from sqlalchemy import inspect, text

from database.models import db
from routes import main_bp, api_bp
from modules.template_filters import register_filters
from cli import register_commands


def _ensure_eval_session_snapshot_column() -> None:
    """Add extraction_snapshot to eval_sessions if missing (SQLite)."""
    try:
        insp = inspect(db.engine)
        cols = [c["name"] for c in insp.get_columns("eval_sessions")]
        if "extraction_snapshot" not in cols:
            db.session.execute(
                text("ALTER TABLE eval_sessions ADD COLUMN extraction_snapshot TEXT")
            )
            db.session.commit()
    except Exception:
        db.session.rollback()


def create_app(config_class=Config) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Ensure directories exist
    for folder in [app.config["UPLOAD_FOLDER"], app.config["OUTPUT_FOLDER"]]:
        Path(folder).mkdir(parents=True, exist_ok=True)

    # Extensions
    db.init_app(app)
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    # Blueprints
    app.register_blueprint(main_bp)
    app.register_blueprint(api_bp)

    # Custom Jinja2 filters
    register_filters(app)

    # CLI commands
    register_commands(app)

    # DB tables
    with app.app_context():
        # Ensure database directory exists
        db_path = Path(app.config["SQLALCHEMY_DATABASE_URI"].replace("sqlite:///", ""))
        db_path.parent.mkdir(parents=True, exist_ok=True)
        db.create_all()
        _ensure_eval_session_snapshot_column()

    # Make config available to templates
    @app.context_processor
    def inject_config():
        return {
            "MODELS": app.config["MODELS"],
            "TASKS": app.config["TASKS"],
            "SCORE_LEVELS": app.config["SCORE_LEVELS"],
        }

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True, host="0.0.0.0", port=5000)
