"""
cli.py — Flask CLI management commands
Run with: flask <command>
"""
import json
import sys
from pathlib import Path

import click
from flask import current_app
from flask.cli import with_appcontext


def register_commands(app):
    """Attach all CLI commands to the Flask app."""
    app.cli.add_command(init_db_cmd)
    app.cli.add_command(seed_demo_cmd)
    app.cli.add_command(list_drawings_cmd)
    app.cli.add_command(run_eval_cmd)
    app.cli.add_command(export_results_cmd)
    app.cli.add_command(check_models_cmd)


# ─────────────────────────────────────────────────────────────────────────────

@click.command("init-db")
@with_appcontext
def init_db_cmd():
    """Initialize the database (create all tables)."""
    from database.models import db
    db.create_all()
    click.echo("✓ Database initialized.")


@click.command("seed-demo")
@with_appcontext
def seed_demo_cmd():
    """Insert a demo session with placeholder data for UI testing."""
    from database.models import db, Drawing, EvalSession, EvalResult
    import datetime

    # Demo drawing
    d = Drawing(
        filename="demo_shaft.pdf",
        original_name="Shaft_Assembly_RevB.pdf",
        file_path="/tmp/demo_shaft.pdf",
        file_size=512000,
        page_count=2,
        description="Demo shaft assembly drawing for UI testing",
    )
    db.session.add(d)
    db.session.flush()

    # Demo session
    s = EvalSession(
        name="Demo_Day1_Eval",
        drawing_id=d.id,
        selected_models=json.dumps(["gemma3_vision", "phi35_vision", "nvidia_llama90b_vision"]),
        selected_tasks=json.dumps(["title_block", "dimensions", "gdt_pmi"]),
        dpi_modes="both",
        input_modes="both",
        status="done",
        completed_at=datetime.datetime.utcnow(),
    )
    db.session.add(s)
    db.session.flush()

    # Demo results
    model_task_scores = [
        ("gemma3_vision", "title_block", "good"),
        ("gemma3_vision", "dimensions", "good"),
        ("gemma3_vision", "gdt_pmi", "moderate"),
        ("phi35_vision", "title_block", "moderate"),
        ("phi35_vision", "dimensions", "moderate"),
        ("phi35_vision", "gdt_pmi", "weak"),
        ("nvidia_llama90b_vision", "title_block", "good"),
        ("nvidia_llama90b_vision", "dimensions", "moderate"),
        ("nvidia_llama90b_vision", "gdt_pmi", "moderate"),
    ]

    sample_tb_json = json.dumps({
        "part_number": "SH-001-B",
        "drawing_number": "DWG-2024-0042",
        "revision": "B",
        "material": "SS 304",
        "units": "mm",
        "scale": "1:2",
        "sheet_number": "1/2",
        "title": "Shaft Assembly",
        "company": "ACME Engineering",
        "date": "2024-03-15",
        "drawn_by": "J.Smith",
        "checked_by": "M.Kumar",
        "approved_by": null,
    }, default=str)

    for mk, tk, score in model_task_scores:
        r = EvalResult(
            session_id=s.id,
            model_key=mk,
            task_key=tk,
            dpi=300,
            input_mode="full",
            prompt_style="controlled",
            raw_output='{"part_number": "SH-001-B", "drawing_number": "DWG-2024-0042"}',
            parsed_json=sample_tb_json if tk == "title_block" else None,
            extraction_score=score,
            json_valid=(score != "failed"),
            fields_correct=5 if score == "good" else (3 if score == "moderate" else 1),
            fields_total=7,
            latency_ms=2800,
            failure_types=json.dumps([] if score == "good" else ["tolerance_omitted"]),
        )
        db.session.add(r)

    db.session.commit()
    click.echo(f"✓ Demo session created (session id={s.id}, drawing id={d.id}).")


@click.command("list-drawings")
@with_appcontext
def list_drawings_cmd():
    """List all uploaded drawings."""
    from database.models import Drawing
    drawings = Drawing.query.all()
    if not drawings:
        click.echo("No drawings uploaded.")
        return
    click.echo(f"\n{'ID':<5} {'Filename':<40} {'Pages':<7} {'Size':>10}")
    click.echo("-" * 65)
    for d in drawings:
        click.echo(f"{d.id:<5} {d.original_name:<40} {d.page_count:<7} {d.file_size//1024:>8}KB")


@click.command("run-eval")
@click.argument("session_id", type=int)
@with_appcontext
def run_eval_cmd(session_id):
    """Run evaluation for SESSION_ID from the command line."""
    import requests as req
    res = req.post(f"http://localhost:5000/api/sessions/{session_id}/run")
    if res.ok:
        data = res.json()
        click.echo(f"✓ Done. {data.get('result_count',0)} results recorded.")
    else:
        click.echo(f"✗ Error: {res.text}")


@click.command("export-results")
@click.argument("session_id", type=int)
@click.option("--output", "-o", default="results.json", help="Output file path")
@with_appcontext
def export_results_cmd(session_id, output):
    """Export session results to JSON."""
    from database.models import EvalResult, EvalSession
    from modules.evaluator import ReportBuilder

    session = EvalSession.query.get(session_id)
    if not session:
        click.echo(f"✗ Session {session_id} not found.")
        sys.exit(1)

    results = EvalResult.query.filter_by(session_id=session_id).all()
    results_dicts = [r.to_dict() for r in results]

    builder = ReportBuilder()
    matrix = builder.build_matrix(results_dicts)
    observations = builder.build_observations(results_dicts)
    recommendation = builder.build_recommendation(matrix["ranked_models"], matrix["matrix"])

    export = {
        "session": session.to_dict(),
        "matrix": matrix,
        "observations": observations,
        "recommendation": recommendation,
        "raw_results": results_dicts,
    }

    Path(output).write_text(json.dumps(export, indent=2, default=str))
    click.echo(f"✓ Exported {len(results_dicts)} results → {output}")


@click.command("check-models")
@with_appcontext
def check_models_cmd():
    """Check connectivity/availability of all configured models."""
    import requests as req

    models = current_app.config["MODELS"]
    ollama_url = current_app.config.get("OLLAMA_BASE_URL", "http://localhost:11434")
    openai_key = current_app.config.get("OPENAI_API_KEY", "")
    mistral_key = current_app.config.get("MISTRAL_API_KEY", "")
    google_key = current_app.config.get("GOOGLE_API_KEY", "")

    click.echo("\n── Model Connectivity Check ──────────────────────────────")

    for key, m in models.items():
        provider = m["provider"]
        label = m["label"]
        status = "?"

        try:
            if provider == "ollama":
                r = req.get(f"{ollama_url}/api/tags", timeout=5)
                pulled = [t["name"] for t in r.json().get("models", [])]
                status = "✓ READY" if any(m["model_id"] in p for p in pulled) else "⚠ NOT PULLED"
            elif provider == "openai":
                status = "✓ KEY SET" if openai_key else "✗ NO KEY"
            elif provider == "mistral":
                status = "✓ KEY SET" if mistral_key else "✗ NO KEY"
            elif provider == "google":
                status = "✓ KEY SET" if google_key else "✗ NO KEY"
        except Exception as e:
            status = f"✗ ERROR: {e}"

        click.echo(f"  [{provider:10}] {label:<30} {status}")

    click.echo()
