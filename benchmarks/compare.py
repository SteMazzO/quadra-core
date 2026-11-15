"""Put runs saved with `run.py --out` side by side.

    uv run --group bench python benchmarks/compare.py before.jsonl after.jsonl

Prints each run's summary on one line, then the receipts the first two runs
score differently, so a change to the parser shows what it won and what it lost.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from scoring import Outcome, summarise

COLUMNS = (
    ("receipts", "n"),
    ("total_accuracy", "total"),
    ("item_price_f1", "itemF1"),
    ("balanced", "balanced"),
    ("exact_receipts", "right"),
    ("ok_share", "ok"),
    ("ok_and_exact", "ok&right"),
)


def load(path: Path) -> dict[str, Outcome]:
    """Read one run: receipt id -> how it scored."""
    outcomes = {}
    for line in path.read_text("utf-8").splitlines():
        row = json.loads(line)
        row.pop("document")
        outcomes[row["id"]] = Outcome(**row)
    return outcomes


def main() -> None:
    """Print the summaries, then what changed between the first two runs."""
    runs = [(Path(name), load(Path(name))) for name in sys.argv[1:]]
    print(f"{'':28}" + "".join(f"{short:>10}" for _key, short in COLUMNS))
    for path, outcomes in runs:
        summary = summarise(list(outcomes.values()))
        cells = (summary.get(key) for key, _short in COLUMNS)
        row = "".join(f"{'' if cell is None else cell:>10}" for cell in cells)
        print(f"{path.stem[:28]:28}{row}")

    if len(runs) < 2:
        return
    (_, before), (_, after) = runs[:2]
    for key in before.keys() & after.keys():
        was, now = before[key], after[key]
        if (was.status, was.exact, was.balanced, was.priced) != (
            now.status,
            now.exact,
            now.balanced,
            now.priced,
        ):
            better = (now.exact, now.balanced, now.priced) > (
                was.exact,
                was.balanced,
                was.priced,
            )
            print(
                f"{'+' if better else '-'} {key}: {was.status} -> {now.status},"
                f" right {was.exact} -> {now.exact},"
                f" found {was.priced} -> {now.priced}"
            )


if __name__ == "__main__":
    main()
