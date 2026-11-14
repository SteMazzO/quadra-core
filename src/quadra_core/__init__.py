"""Read a shop or restaurant receipt from a photo.

`parse_image(path)` returns a Result whose `status` is "ok", "review" or "failed".
With "review", `document["review"]` says what a person should check, field by field.
"""

from __future__ import annotations

from pathlib import Path

from quadra_core.parse import Result, parse_image, parse_tsv
from quadra_core.pipeline.rapid import OcrError

# The JSON Schema every document validates against.
SCHEMA_PATH = Path(__file__).parent / "schema" / "receipt-3.0.0.schema.json"

__all__ = [
    "SCHEMA_PATH",
    "OcrError",
    "Result",
    "parse_image",
    "parse_tsv",
]
