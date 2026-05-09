"""Jinja template filters."""
import json


def register_filters(app):
    @app.template_filter("pretty_json")
    def pretty_json(value):
        if value is None:
            return "null"
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except Exception:
                return value
        return json.dumps(value, indent=2, ensure_ascii=True)

