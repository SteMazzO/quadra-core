"""OCR engines the benchmark compares, with their output cached on disk.

An engine is named with its options: 'rapidocr', 'rapidocr:det=medium,rec=medium',
'tesseract'. Each image is read once per engine and options; after that only
the parsing runs, so the parser can be changed and scored fast.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
from pathlib import Path

from quadra_core import Result, parse_image, parse_tsv
from quadra_core.pipeline import rapid

# Threads per OCR process: the benchmark runs several processes side by side.
THREADS = 2


def to_tsv(words) -> str:
    """Write (text, left, top, width, height) boxes as Tesseract would."""
    rows = []
    for text, left, top, width, height in words:
        # A transcribed box can hold several words: share its width by length.
        step = width / max(1, len(text))
        start = 0
        for part in text.split():
            start = text.index(part, start)
            rows.append(
                f"5\t1\t1\t1\t1\t{len(rows) + 1}\t{round(left + start * step)}"
                f"\t{round(top)}\t{round(len(part) * step)}\t{round(height)}"
                f"\t100\t{part}"
            )
            start += len(part)
    return "\n".join([rapid.TSV_HEADER, *rows]) + "\n"


def cached(read, directory: Path):
    """Wrap an image -> text function so that each image is only read once."""

    def wrapper(image) -> str:
        head = repr((image.mode, image.size)).encode()
        key = hashlib.sha1(head + image.tobytes()).hexdigest()
        path = directory / f"{key}.txt"
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            path.write_text(read(image), "utf-8")
        return path.read_text("utf-8")

    return wrapper


def _rapidocr(path: Path, cache: Path, spec: str) -> Result:
    """Run the library's own photo pipeline, with every RapidOCR call cached."""
    options = dict(option.split("=") for option in spec.split(",") if option)

    def read(image) -> str:
        lines = rapid.read_lines(image, threads=THREADS, **options)
        return json.dumps(lines, ensure_ascii=False)

    memo = cached(read, cache / "ocr" / f"rapidocr-{spec or 'default'}")

    def rapidocr(image) -> list[rapid.TextLine]:
        return [tuple(line) for line in json.loads(memo(image))]

    return parse_image(path, read=rapidocr)


def _tesseract(path: Path, cache: Path) -> Result:
    """Feed Tesseract's words to the parser as they come: any OCR can be."""
    if shutil.which("tesseract") is None:
        raise SystemExit("tesseract is not installed")

    def read(image) -> str:
        png = io.BytesIO()
        image.save(png, format="PNG")
        command = ["tesseract", "-", "-", "--psm", "4", "-l", "ita", "tsv"]
        done = subprocess.run(
            command, input=png.getvalue(), capture_output=True, check=True
        )
        return done.stdout.decode("utf-8", "replace")

    image = rapid.open_photo(path)
    return parse_tsv(cached(read, cache / "ocr" / "tesseract-plain")(image))


def read(sample, engine: str, cache: Path) -> Result:
    """Parse one sample: its ground-truth words, or its photo with the named engine."""
    if engine == "truth":
        return parse_tsv(to_tsv(sample.words))
    # The photo exactly as the dataset has it, as a file like any user's photo.
    path = cache / "photos" / sample.id
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(sample.image)

    name, _, spec = engine.partition(":")
    if name == "tesseract":
        return _tesseract(path, cache)
    if name == "rapidocr":
        return _rapidocr(path, cache, spec)
    raise SystemExit(f"unknown engine: {engine}")
