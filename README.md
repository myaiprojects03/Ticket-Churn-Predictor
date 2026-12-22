# Churn Radar (Ticket Churn Predictor)

A local tool that turns a weekly Freshdesk ticket export into an early-warning view of
which accounts may cancel and which product problems are spiking. Everything runs on the
workstation. No ticket text or personal data is sent to any outside service.

## Status

| Phase | Scope | State |
|---|---|---|
| 1 | Ticket intake and cleaning | Done |
| 2 | Churn scoring and issue clustering | Not started |
| 3 | Local dashboard and Excel action pack | Not started |
| 4 | Windows setup and handover | Not started |

## Phase 1: what it does

`python -m radar.ingest <export.csv|export.xlsx>`

- Reads CSV or XLSX exports through `column_mapping.json`
- Repairs encodings (UTF-8, Windows-1252, UTF-16) and strips HTML
- Masks emails, phone numbers and card-like numbers in memory, plus an optional custom list
- Checks dates and MRR, listing skipped rows by row number and reason (never with ticket text)
- Saves masked tickets to a local SQLite history that grows with each weekly run

Settings live in `config.yaml`: scoring weights, tier cut-offs, the 3x velocity spike rule
and the custom masking list (the scoring settings are used from Phase 2).

## Layout

```
config.yaml        settings
radar/             the code (ingest, masking, cleaning, history, config)
tests/             automated tests
```

## Client files (not in this repository)

These are private and are listed in `.gitignore`. To run the tool, put them in the project folder:

- `column_mapping.json`: maps the Freshdesk headers to internal fields and sets masking rules
- `churn_archetypes.json`: the five ticket categories, weights, escalation phrases and examples
- a weekly export, for example in `sample-inputs/`

## Tests

```
pip install pandas pyyaml chardet beautifulsoup4 openpyxl pytest
python -m pytest tests -q
```

Tests that need the client's sample export are skipped when that file is not present.
Pinned versions arrive with the Windows setup in Phase 4.
