"""Render the experience JSON Schema (kept in `schema/experience.schema.json`)."""

import json
from pathlib import Path

from resumefit.experience.models import ExperienceFile

SCHEMA_PATH = Path(__file__).resolve().parents[3] / "schema" / "experience.schema.json"


def render_schema() -> str:
    return json.dumps(ExperienceFile.model_json_schema(), indent=2) + "\n"
