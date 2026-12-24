# Ticket Churn Predictor

A local tool that turns a weekly Freshdesk ticket export into an early-warning view of
which accounts may cancel and which product problems are spiking. Everything runs on the
workstation. No ticket text or personal data is sent to any outside service.

## Status

| Phase | Scope | State |
|---|---|---|
| 1 | Ticket intake and cleaning | Done |
| 2 | Churn scoring and issue clustering | Built, being reviewed |
| 3 | Local dashboard and Excel action pack | Built, being reviewed |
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

## Phase 2: what it does

`python -m radar.analyze <export.csv|export.xlsx>` (or no file, to use the history store)

- Classifies each ticket into the five categories from `churn_archetypes.json`, using escalation
  phrases plus similarity to the example tickets (local sentence embeddings)
- Scores every account 0 to 100: 45% ticket severity, 35% ticket-volume velocity, 20% MRR, then
  Critical (75+), Watch (45 to 74) or Healthy. Closed and Resolved tickets count half as much as
  Open and Pending in the severity part (feature requests are exempt and always count in full, since
  agents often close them once logged while the product gap remains)
- A ticket spike (3x the baseline, with at least 5 tickets in 14 days, or 5+ tickets and no earlier
  history) forces Critical even when every ticket is polite
- Until 14 days of history exist before the recent window, volume is compared over the last 5 days
  against the earlier days in the data
- Groups repeated bugs and missing-feature requests into incidents (AgglomerativeClustering), labelled
  with TF-IDF phrases and the most typical ticket, with ticket count, accounts affected and MRR at risk
- Writes `output/account_risk.csv`, `output/bug_clusters.csv` and `output/tagged_tickets.csv`

The embedding model (`all-MiniLM-L6-v2`, about 90 MB) is read from the `models/` folder, which is not
in the repository. The tool never downloads anything while it runs. To fetch the model once on a
machine with internet access:

```
python -c "from huggingface_hub import snapshot_download as d; d('sentence-transformers/all-MiniLM-L6-v2', local_dir='models/all-MiniLM-L6-v2', allow_patterns=['*.json','*.txt','*.safetensors','1_Pooling/*'])"
```

Phase 4 bundles the model with the package so nothing is downloaded at the client.

## Phase 3: dashboard and weekly action pack

`python -m radar.serve` opens the dashboard at http://localhost:8000 (this computer only).

- Upload the weekly Freshdesk export in the page. It is cleaned, masked, scored and clustered, and the
  results are saved, so the page opens instantly next time
- KPI cards for Critical, Watch and Healthy, with filters for risk tier, cluster theme, MRR impact and
  account name. The repeated-problems panel recalculates for whatever accounts are shown
- Click an account to see why it scored as it did: the score breakdown, the ticket-spike override if it
  applied, the change since the last run and its masked tickets
- **Download action pack** gives `Weekly_CS_Action_Pack.xlsx` with the tabs `At_Risk_Accounts`,
  `Top_Bug_Clusters` and `Tagged_Tickets`, tier colours and frozen header rows
- Works offline: no fonts, scripts or images are loaded from the internet

`python -m radar.analyze <export>` also saves its results for the dashboard.

## Layout

```
config.yaml        settings
radar/             the code (ingest, masking, cleaning, history, config,
                   classify, velocity, scoring, clustering, analyze,
                   results, report, server, serve, web/ for the dashboard page)
tests/             automated tests
```

## Client files (not in this repository)

These are private and are listed in `.gitignore`. To run the tool, put them in the project folder:

- `column_mapping.json`: maps the Freshdesk headers to internal fields and sets masking rules
- `churn_archetypes.json`: the five ticket categories, weights, escalation phrases and examples
- a weekly export, for example in `sample-inputs/`

## Tests

```
pip install pandas pyyaml chardet beautifulsoup4 openpyxl scikit-learn sentence-transformers pytest
python -m pytest tests -q
```

Tests that need the client's sample export or the local embedding model are skipped when those are not present.
Pinned versions arrive with the Windows setup in Phase 4.
