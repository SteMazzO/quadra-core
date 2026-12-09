# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-09

### Added

- Receipts from any shop and country are read with no configuration.
- Photos are read with RapidOCR (PP-OCR models on ONNX Runtime), installed with `pip install "quadra-core[rapidocr]"`. On real photos it reads about three times as many receipts fully right as Tesseract did; see the README.
- `parse_image(read=...)` takes any other OCR engine as a function.
- `merchant`: the name printed at the top of the receipt, and the Italian VAT number when its check digit holds.
- `date`: the day the receipt was issued, and the time on a 24-hour clock.
- `payments`, `totals.paid_minor`, `totals.change_minor` and `totals.total_confirmed`.
- The money format is detected per receipt: `1.234,56`, `1,234.56`, whole numbers like `12,000`, or three decimals.
- Quantities are found wherever they are printed: before the name, before the price, as `x2`, or on a line of their own, whichever way round (`2 x 0,120 EUR`, `Cad 0,30 Pz. 6`).
- A name printed on the line above or below its price is joined to it, and a name printed over two lines is put together.
- A column of tax rates beside the prices is told from a column of unit prices.
- Column headings say where the items start: what is priced above them is not an item.
- Italian footers: `Subtot`, `Importo pagato`, `Totale pagato`, and payments listed twice.
- `charges`: tax, service, rounding and footer discounts, each saying whether the total includes it on top of the items. Tax printed after the total and paid on top of it is added.
- `totals.subtotal_minor`, `totals.tax_minor` and `decimal_places`.
- Footer labels are recognised in the main languages written in Latin script.
- Cash rounding printed under the total is counted, so the total is what was paid.
- A photo that does not add up is read once more at another size, and the better reading is kept.
- A price or discount that was only half read is completed from the total, when the receipt is off by exactly an amount ending in the digits that were read.
- `benchmarks/`, which scores the library on public datasets (CORD, SROIE, Open Prices, a synthetic set), parser alone or from the photos.

### Changed

- **Breaking:** new JSON schema, `receipt-3.0.0`. `profile` and `currency` are gone; adjustments no longer carry `kind`; `ocr` now holds the engine's name and the mean confidence of the words.
- **Breaking:** `parse_tsv` no longer takes `image=`.
- Words are grouped into lines following the slope of the paper, and where two words want the same place in a row the nearer one has it.
- A price may miss a printed subtotal by one unit of rounding and still balance.
- A price is flagged as implausible only above the total before discounts.

### Removed

- **Breaking:** Tesseract, with its preprocessing and the re-read of the price column. Words from Tesseract, or any OCR, can still be parsed with `parse_tsv`.
- **Breaking:** shop profiles, the `profile=` argument, `--profile`, the `profiles` command and `ProfileError`.
- The `line_removed` review code and the `price_reread` flag.
- `tools/calibrate.py`; `benchmarks/show.py` shows what the parser saw.

### Fixed

- A photo with a malformed EXIF block raised an error.
- A column heading over the prices could push every price down a row.
- A price glued to its currency, `2,58EUR`, was not read.
- A product whose name is one letter from a footer label, `IMPORTS`, ended the items.
- A pack size in a product name, `UOVA FRESCHE 6 PEZZI`, ended the items.

## [0.2.0] - 2026-10-01

### Added

- `review`: a list of what a person should check, one entry per field, with the item and a plain message.
- `needs_review` on every item and discount, to highlight just those rows.
- Discounts point to the item they apply to, and items show their own `discount_minor`.
- `totals.total_source`: where the total came from (`printed`, `payments` or `supplied`).
- When the total doesn't add up, the review names the lines whose price couldn't be read.
- A price higher than the whole receipt is flagged.
- Crumpled receipts get a second reading with finer lighting correction.
- The price column re-read handles common misreads: a lost leading `1`, a missing comma, `=` instead of `-`.
- Esselunga receipts are recognised even when the header is cut off.
- `OcrError` is exported.
- `--total` takes amounts as printed, e.g. `101,25`.

### Changed

- **Breaking:** the status is now `ok`, `review` or `failed` (`partial` is gone). Exit codes are 0, 1, 2.
- **Breaking:** `parse_image` and `parse_tsv` return a `Result` (`status`, `document`, `tsv`, `image`) instead of a tuple.
- **Breaking:** the arguments are now `profile=` and `total=`, replacing `profile_id=` and `printed_total=`.
- **Breaking:** new JSON schema, `receipt-2.0.0`.
- A price fixed by the re-read is trusted only if the total was confirmed twice and every re-read agrees. Otherwise it goes to review as a suggestion.
- Prices are never adjusted towards a total that the payment line contradicts.
- Warnings no longer change the status.
- Description confidence is the average of its words, not the worst one.
- The same input always gives the same output.
- The price column is re-read three ways, and the readings vote.

### Removed

- The `merchant`, `transaction`, `source` and `receipt_id` fields, which were always empty.
- Review bookkeeping fields (`sampled`, `mode`, `state`, `reviewed_at`…) and the `review=` argument.
- `profile.match_confidence`.
- `no_review`, `read_input`, `load`, `select`, `available` and `Profile` from the top-level package.
- `tools/try_photo.py`.

### Fixed

- A discount that lost its minus sign added money instead of taking it off.
- `di cui IVA` and the VAT legend became items when the total was unreadable.
- A misread total line could become an item.
- Invalid VAT codes like `e` or `i`. An unreadable code is now empty.
- VAT markers and crease marks stuck to descriptions.
- Prices and discounts lost over receipt creases are recovered.
- The `printed_total_not_found` warning stayed even after typing the total in.
- `import quadra_core` failed on Windows.
- The CLI showed a traceback for OCR errors and non-text files.

## [0.1.0] - 2026-09-11

### Added

- First release.

[0.3.0]: https://github.com/SteMazzO/quadra-core/compare/0.2.0...0.3.0
[0.2.0]: https://github.com/SteMazzO/quadra-core/compare/0.1...0.2.0
[0.1.0]: https://github.com/SteMazzO/quadra-core/releases/tag/0.1
