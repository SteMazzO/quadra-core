"""Score quadra-core on a public receipt dataset.

    uv run --group bench python benchmarks/run.py cord --split validation
    uv run --group bench python benchmarks/run.py synthetic --split IT
    uv run --group bench python benchmarks/run.py openprices --split IT \
        --engine rapidocr --jobs 6

`--engine truth` feeds the dataset's own transcription to the parser, which
scores the parsing alone. Any other engine reads the photos: see engines.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from datasets import DATASETS
from engines import read
from scoring import Outcome, Sample, score, summarise


def work(sample: Sample, engine: str, cache: Path) -> tuple[Outcome, dict]:
    """Parse and score one sample."""
    document = read(sample, engine, cache).document
    return score(sample, document), document


def main() -> None:
    """Run the benchmark and print its summary as JSON."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=sorted(DATASETS))
    ap.add_argument("--split", default="validation", help="or a country: IT, DE...")
    ap.add_argument("--engine", default="truth")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=1, help="processes to run side by side")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache/quadra-bench")
    ap.add_argument("--out", type=Path, help="write one JSON line per receipt here")
    args = ap.parse_args()

    samples = islice(DATASETS[args.dataset](args.cache, args.split), args.limit)
    job = partial(work, engine=args.engine, cache=args.cache)
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            results = list(pool.map(job, samples))
    else:
        results = [job(sample) for sample in samples]

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as file:
            for outcome, document in results:
                row = {**asdict(outcome), "document": document}
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summarise([outcome for outcome, _document in results]), indent=1))


if __name__ == "__main__":
    main()
