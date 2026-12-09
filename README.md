# Quadra core

[![License: MIT](https://img.shields.io/github/license/SteMazzO/quadra-core?logo=Open+Source+Initiative)](https://opensource.org/license/mit)
[![PyPI version](https://img.shields.io/pypi/v/quadra-core?logo=pypi)](https://pypi.org/project/quadra-core/)
[![PyPI Python](https://img.shields.io/pypi/pyversions/quadra-core?logo=pypi)](https://pypi.org/project/quadra-core/)
[![codecov](https://codecov.io/github/SteMazzO/quadra-core/coverage.svg?branch=main)](https://codecov.io/github/SteMazzO/quadra-core?branch=main)

Reads a shop or restaurant receipt from a photo: the items, the discounts, the total, how it was paid, who issued it and when. No LLM, no network calls, no per-shop configuration: [RapidOCR](https://github.com/RapidAI/RapidOCR) reads the words on your own CPU, then geometry and arithmetic do the rest. Italian receipts come first; the rest of the world is supported and measured where public data exists.

```python
from quadra_core import parse_image

receipt = parse_image("receipt.jpg")

receipt.status  # "ok", "review" or "failed"
receipt.document  # the items, discounts and totals, ready for JSON
```

    pip install "quadra-core[rapidocr]"

The OCR models ship inside the `rapidocr` package, so nothing is downloaded at run time. Without the extra, `parse_tsv` still parses words read by any other OCR.

## One status to look at

| status | meaning |
|---|---|
| `ok` | Every line adds up to the receipt's total, and nothing on the receipt contradicts it. Nothing to check. |
| `review` | Usable, but a person should check the fields listed in `document["review"]`. Only those. |
| `failed` | No items were found. |

Each review entry names the field, the item it concerns, and what went wrong, in simple terms:

```json
"review": [
  {"code": "total_mismatch", "field": "total", "item": null,
   "message": "The lines add up to 90,09, but the total is 101,25."},
  {"code": "price_missing", "field": "price", "item": null,
   "message": "No price read for “BANANE”."}
]
```

Items with an entry also carry `"needs_review": true`, so a review screen can highlight just those rows. Everything else in `warnings` is for debugging and never changes the status.

A photo that shows only part of a receipt, with no total in the picture, can never be `ok`: there is nothing to check its lines against. It comes back as `review` with `total_missing`.

## How it decides

Nothing is configured per shop. The parser works out from the receipt itself how money is printed (`1.234,56`, `1,234.56`, or whole numbers like `12,000`), where the price column is, whether a column of tax rates stands beside it, and whether quantities are printed before the name, before the price, or on a line of their own (`2 x 0,120 EUR`, `0,594 kg x 3,49 EUR/kg`, `Cad 0,30 Pz. 6`). The footer is found by the words receipts use for it (total, subtotal, tax, service, discount, cash, change, amount paid) in the main languages written in Latin script, and the column headings (`DESCRIZIONE IVA Prezzo(€)`) say where the items start.

The line totals plus the discounts have to equal the total, so the parser can check its own work. Tax is printed the same way whether prices include it or not, so the arithmetic decides: a tax or service line counts as added on top only if the total needs it. The payment lines are a second reading of the total: when they agree with it, the total is confirmed. Where cash is rounded to five cents, the total is what was paid, and the rounding is listed under `charges`.

The arithmetic also mends one thing. When a receipt is off by exactly the amount of a line whose price was only half read (`20-S` on a receipt that is 1,20 over), that line gets the missing amount. It is accepted without review only if the total was confirmed; otherwise the line goes to review with the amount as a suggestion. Nothing is ever worked out towards a total that the payment contradicts.

If the first reading does not add up, the photo is read once more at another size (larger, or sized to bring very small or very large text to a good height) and the better reading is kept.

## When the total is unreadable

Type it in, and every line is checked against it:

```python
receipt = parse_image("receipt.jpg", total=10125)  # minor units: 101,25
```

## Command line

    quadra-core parse receipt.jpg                 # prints the JSON
    quadra-core parse receipt.jpg --total 101,25
    quadra-core parse words.tsv                   # words from another OCR

The exit code is the status: 0 ok, 1 review, 2 failed, 3 error.

## The document

| key | what it holds |
|---|---|
| `status`, `review` | as above |
| `merchant` | the name printed at the top, and the Italian VAT number (`vat_id`) when one is printed and its check digit holds |
| `date` | the day as `YYYY-MM-DD` and the time as `HH:MM` |
| `line_items` | description, quantity (a decimal string), unit price, line total, the discount printed under it, VAT code, and where it sits on the photo |
| `adjustments` | the discounts printed among the items, each pointing at the item it applies to |
| `charges` | tax, service, rounding and footer discounts, each with `applied`: whether the total includes it on top of the items |
| `payments` | one entry per payment line, with its label and amount |
| `totals` | the items' sum, discounts, the printed subtotal and tax, the computed total, the total it was checked against, where that came from (`printed`, `payments` or `supplied`) and whether a second reading confirmed it, what was paid, the change, and the difference |
| `decimal_places` | how many digits of every amount are decimals on this receipt: 2 for euros, 0 for rupiah |
| `warnings`, `ocr` | debugging detail |

Money is always in integer minor units (cents, or whole units where `decimal_places` is 0). A field the parser could not read is `null`; it is never guessed. [The JSON Schema](src/quadra_core/schema/receipt-3.0.0.schema.json) is exported as `quadra_core.SCHEMA_PATH`.

`receipt.tsv` and `receipt.image` hold the words and the photo that item boxes refer to, if you want to archive them. You can re-parse the TSV later with `parse_tsv`, without the photo.

## Another OCR engine

The parser only needs words and where they are. To read photos with something else, hand `parse_image` a function that takes an upright RGB image and returns its lines of text, each as the text, a score from 0 to 1, and its four corners clockwise from the top left:

```python
receipt = parse_image("receipt.jpg", read=my_engine)
```

Or feed `parse_tsv` words in the TSV columns Tesseract writes (`left`, `top`, `width`, `height`, `conf`, `text`).

## Accuracy

Everything below is measured by `benchmarks/` on public data, from the photo to the JSON unless it says "parser alone". Nothing else is claimed. A receipt is *right* when every annotated amount is: each line total and the total.

### Italian receipts

382 photos of receipts from Italian shops (Poli, MD, Esselunga, Lidl, MPREIS, Conad, Decò, Aldi, Coop, Eurospin and more), from [Open Prices](https://prices.openfoodfacts.org). Volunteers typed in a few prices of each receipt, its date and its shop. No public set of real Italian receipts has every line annotated, so two things are measured: whether a receipt passes its own arithmetic (`ok`), and whether the prices a person typed in are found on it.

    uv run --group bench python benchmarks/run.py openprices --split IT --engine rapidocr --jobs 6

| | |
|---|---|
| photos with a total in the picture and read | 264 of 382 (the others are mostly cropped to a few lines) |
| called `ok` | 226: 86% of those 264, 59% of all 382 |
| typed-in prices found | 92% of 764 |
| typed-in prices found on receipts called `ok` | 96% of 497 |
| date right, where a date is read (232 photos) | 95% |
| VAT number read | 65% |
| name matches the shop on the map | 49% |

The typed-in prices not found on `ok` receipts that were looked at one by one were not printed on the receipt: prices worked out after a promotion, a cent off, or the unit price of a quantity. Of the eleven dates that differ, nine are the date as it was read off the receipt, which the volunteer entered differently (five of them by one day; two were checked by eye), and two are misreads. The name is the weak field: a logo in script is often unreadable and a franchise prints its own company name, so use `vat_id` to recognise a shop.

What still goes wrong on Italian receipts, most common first: a photo cropped above the total (always `review`), rows paired with the wrong price where the paper is curled, and prices the OCR misreads on long receipts photographed small.

### Other countries

| | parser alone | from the photo |
|---|---|---|
| **CORD** test, 100 Indonesian receipts, held out until the end | 81% right, total 91%, line totals F1 0.95; 74% `ok`, all of them right | 70% right, total 85%, line totals F1 0.91; 59% `ok`, all of them right |
| CORD validation, 100 (worked on) | 91% right; 87% `ok`, 85 of 87 right | 81% right; 75% `ok`, 73 of 75 right |
| CORD train sample, 200 | 83% right; 76% `ok`, all right | 68% right; 62% `ok`, 123 of 124 right |
| **SROIE** train, 626 Malaysian receipts, held out until the end | total 94.7%, date 99.3%, company 87%; 74% `ok`, 460 of 465 with the right total | total 93.4%, date 97.4%, company 82%; 68% `ok`, 418 of 427 with the right total |
| SROIE test, 361 (worked on) | total 94.7%, date 99.2%, company 86% | total 92.0%, date 96.3%, company 81% |
| Synthetic Italian receipts, 155 | 100% right | 100% right |

"Parser alone" feeds the dataset's own transcription to `parse_tsv`. The two held-out sets were first run once, with nothing tuned on them; a code review followed, and the numbers are from the run after it. On CORD test no receipt changed. On SROIE train three did: one more is `ok` and one more date is right. The two CORD validation receipts called `ok` but scored wrong are annotation slips in the dataset. SROIE annotates only the total, the date and the company; where cash was rounded its total is sometimes the figure before the rounding, which is counted as right. The synthetic receipts are rendered from a few templates: they catch regressions and say little about real paper. Receipts in scripts other than Latin are untested.

### Why RapidOCR

The same parser fed by Tesseract 4.1 with its own preprocessing, up to three readings per photo and a vote on the price column, measured just before that code was removed:

| | Tesseract | RapidOCR |
|---|---|---|
| Italian photos called `ok` | 19% | 59% |
| Italian typed-in prices found | 69% | 92% |
| CORD validation, receipts right | 23% | 81% |
| Synthetic Italian renders, receipts right | 95% | 100% |

RapidOCR's larger models were set aside: they take about seven times as long and have to be downloaded, and whether they read better was not measured to the end.

### Speed

On a desktop CPU with 12 threads, 40 of the Italian photos took a median of 1.9 s each when the first reading added up and 2.5 s (5.3 s at most) when the photo was read twice. Loading the models takes about 5 s, once per process. No GPU is used.

`benchmarks/show.py` prints what the parser saw on any receipt. `run.py --out` saves every parsed receipt, and `benchmarks/compare.py` puts two such runs side by side and lists the receipts that changed. Datasets are downloaded from their own homes into `~/.cache/quadra-bench`, each under its own licence.

## Development

    uv run ruff format . && uv run ruff check . && uv run pytest

## Licence

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
