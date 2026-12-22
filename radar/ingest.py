"""Read a weekly Freshdesk export, clean it, mask personal data and save it.

Run from the project folder:
    python -m radar.ingest sample-inputs/Freshdesk_Weekly_Export_Sample.csv

Pipeline: decode -> map columns -> clean text (mojibake, HTML) -> mask PII ->
validate rows -> history store. Raw (unmasked) text is never written anywhere;
it only exists in memory until masking has run.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .cleaning import clean_text, decode_bytes
from .config import ConfigError, load_config
from .history import HistoryStore, file_sha256
from .masking import Masker

REQUIRED = ["ticket_id", "account_name", "mrr_value", "created_at"]
TEXT_FIELDS = ["subject", "body"]
OPTIONAL = ["status"]
ALL_FIELDS = REQUIRED + OPTIONAL + TEXT_FIELDS

_CSV_SUFFIXES = {".csv", ".txt", ".tsv"}
_XLSX_SUFFIXES = {".xlsx", ".xlsm", ".xls"}


class IngestError(Exception):
    """The file cannot be used at all (as opposed to a few bad rows)."""


@dataclass
class IngestResult:
    df: pd.DataFrame
    rejects: list[dict] = field(default_factory=list)       # {row, ticket_id, reason}; never ticket text
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


# --------------------------------------------------------------------- mapping

def load_column_mapping(path: str | Path) -> dict:
    try:
        mapping = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise IngestError(f"column mapping file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise IngestError(f"column_mapping.json is not valid JSON: {exc}") from None
    cmap = mapping.get("column_map")
    if not isinstance(cmap, dict):
        raise IngestError("column_mapping.json needs a 'column_map' section.")
    missing = [f for f in REQUIRED if f not in cmap]
    if missing or not any(f in cmap for f in TEXT_FIELDS):
        need = missing + ([] if any(f in cmap for f in TEXT_FIELDS) else ["subject or body"])
        raise IngestError(f"column_mapping.json is missing: {', '.join(need)}")
    return mapping


def _norm_header(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).replace("\ufeff", "")).strip().casefold()


def _apply_mapping(raw: pd.DataFrame, cmap: dict) -> pd.DataFrame:
    """Rename export headers to internal names. Matching ignores case and spacing."""
    lookup = {_norm_header(c): c for c in raw.columns}
    picked, absent = {}, []
    for internal in ALL_FIELDS:
        if internal not in cmap:
            continue
        src = lookup.get(_norm_header(cmap[internal]))
        if src is None:
            absent.append((internal, cmap[internal]))
        else:
            picked[internal] = src
    required_absent = [(i, h) for i, h in absent if i in REQUIRED]
    text_present = [f for f in TEXT_FIELDS if f in picked]
    if required_absent or not text_present:
        names = [f"'{h}' (for {i})" for i, h in required_absent] or ["a Subject or Description column"]
        raise IngestError(
            "The export is missing expected column(s): "
            + ", ".join(names)
            + ". Columns found: "
            + ", ".join(str(c) for c in raw.columns)
        )
    out = pd.DataFrame({internal: raw[src] for internal, src in picked.items()})
    for f in ALL_FIELDS:
        if f not in out.columns:
            out[f] = ""
    return out[ALL_FIELDS]


# ---------------------------------------------------------------------- reading

def _read_csv_text(text: str) -> pd.DataFrame:
    sample = text[:8192]
    try:
        delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delim = ","
    return pd.read_csv(io.StringIO(text), sep=delim, dtype=str, keep_default_na=False, engine="python")


def read_export(path: str | Path, cmap: dict, sheet: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Read a CSV or XLSX export. Returns (table with internal column names, info)."""
    path = Path(path)
    if not path.is_file():
        raise IngestError(f"file not found: {path}")
    suffix = path.suffix.lower()
    info: dict = {"file": path.name}
    if suffix in _XLSX_SUFFIXES:
        try:
            sheets = pd.read_excel(
                path, sheet_name=sheet if sheet else None, dtype=str, keep_default_na=False, engine="openpyxl"
            )
        except Exception as exc:  # corrupt or password-protected workbook
            raise IngestError(f"could not open the Excel file ({type(exc).__name__}). Is it protected or damaged?") from None
        if isinstance(sheets, pd.DataFrame):
            sheets = {sheet: sheets}
        last_err = None
        for name, frame in sheets.items():
            try:
                mapped = _apply_mapping(frame, cmap)
            except IngestError as exc:
                last_err = exc
                continue
            info.update(encoding="n/a (xlsx)", sheet=str(name))
            return mapped, info
        raise last_err or IngestError("the workbook has no sheets")
    if suffix in _CSV_SUFFIXES or suffix == "":
        text, enc = decode_bytes(path.read_bytes())
        info["encoding"] = enc
        try:
            raw = _read_csv_text(text)
        except Exception as exc:
            raise IngestError(f"could not read the CSV ({type(exc).__name__}: {exc})") from None
        return _apply_mapping(raw, cmap), info
    raise IngestError(f"unsupported file type '{suffix}'. Use .csv or .xlsx.")


# ------------------------------------------------------------------- validation

def _parse_mrr(value: object) -> float | None:
    text = str(value).strip()
    if not text:
        return None
    text = re.sub(r"(?i)usd|us\$|\$|,|\s", "", text)
    try:
        number = float(text)
    except ValueError:
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _normalise_account(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).replace("\u00a0", " ")).strip()


# ---------------------------------------------------------------------- the run

def process_frame(
    frame: pd.DataFrame,
    cfg: dict,
    masker: Masker,
    known_mrr: dict[str, float] | None = None,
) -> IngestResult:
    """Clean, mask and validate a mapped table. Pure function (no files touched)."""
    known_mrr = known_mrr or {}
    min_mrr = float(cfg["ingest"]["min_mrr"])
    rejects: list[dict] = []
    warnings: list[str] = []
    mask_counts: Counter = Counter()
    flag_counts: Counter = Counter()
    repaired_mrr = 0
    rows = []

    created = pd.to_datetime(
        frame["created_at"].astype(str).str.strip().replace("", pd.NA),
        errors="coerce",
        format="mixed",
        dayfirst=bool(cfg["ingest"]["dayfirst"]),
        utc=True,
    ).dt.tz_convert(None)  # timezone-aware stamps are converted to UTC; plain ones are kept as written

    for pos, (idx, src) in enumerate(frame.iterrows()):
        row_no = pos + 2  # spreadsheet row number (header is row 1)
        ticket_id = str(src["ticket_id"]).strip()
        account = _normalise_account(src["account_name"])
        if not ticket_id:
            rejects.append({"row": row_no, "ticket_id": "", "reason": "missing ticket id"})
            continue
        if not account:
            rejects.append({"row": row_no, "ticket_id": ticket_id, "reason": "missing company name"})
            continue
        ts = created.iloc[pos]
        if pd.isna(ts):
            rejects.append({"row": row_no, "ticket_id": ticket_id, "reason": "date could not be read"})
            continue
        mrr = _parse_mrr(src["mrr_value"])
        if mrr is None:
            if account in known_mrr:
                mrr = known_mrr[account]
                repaired_mrr += 1
            else:
                rejects.append({"row": row_no, "ticket_id": ticket_id, "reason": "MRR missing or not a number"})
                continue
        if mrr < min_mrr:
            rejects.append({"row": row_no, "ticket_id": ticket_id, "reason": "MRR below the allowed minimum"})
            continue

        # Clean first (HTML, encoding repairs), then mask. Raw text stays local to this loop.
        texts = {}
        for fld in TEXT_FIELDS:
            clean, flags = clean_text(src[fld])
            for k in flags:
                flag_counts[k] += 1
            masked, counts = masker.mask(clean)
            mask_counts.update(counts)
            texts[fld] = masked
        if not texts["subject"] and not texts["body"]:
            rejects.append({"row": row_no, "ticket_id": ticket_id, "reason": "no subject or description text"})
            continue

        status = re.sub(r"\s+", " ", str(src["status"])).strip().title() or "Unknown"
        rows.append(
            {
                "ticket_id": ticket_id,
                "account_name": account,
                "mrr_value": mrr,
                "created_at": ts,
                "status": status,
                "subject": texts["subject"],
                "body": texts["body"],
            }
        )

    df = pd.DataFrame(rows, columns=["ticket_id", "account_name", "mrr_value", "created_at", "status", "subject", "body"])

    # Duplicate ticket ids inside one file: keep the last copy.
    dupes = int(df.duplicated("ticket_id", keep="last").sum())
    if dupes:
        df = df.drop_duplicates("ticket_id", keep="last")
        warnings.append(f"{dupes} duplicate ticket id(s) in the file; the last copy of each was kept.")

    if repaired_mrr:
        warnings.append(f"{repaired_mrr} row(s) had no MRR; the account's last known MRR from history was used.")
    if flag_counts.get("mojibake"):
        warnings.append(f"Repaired garbled characters in {flag_counts['mojibake']} text field(s).")

    # Consistency checks (warnings only).
    if not df.empty:
        multi = df.groupby("account_name")["mrr_value"].nunique()
        for acct in multi[multi > 1].index:
            warnings.append(f"Account '{acct}' has more than one MRR value in this file; the newest ticket's value is used.")
        folded = df["account_name"].str.casefold().groupby(df["account_name"].str.casefold()).ngroups
        if folded != df["account_name"].nunique():
            warnings.append("Some company names differ only by upper/lower case. They are treated as different accounts.")
        now = pd.Timestamp.now()
        future = int((df["created_at"] > now + pd.Timedelta(days=1)).sum())
        if future:
            warnings.append(f"{future} ticket(s) are dated in the future.")
        old = int((df["created_at"] < now - pd.Timedelta(days=365 * 5)).sum())
        if old:
            warnings.append(f"{old} ticket(s) are dated more than 5 years ago.")

    df = df.sort_values(["created_at", "ticket_id"]).reset_index(drop=True)
    stats = {
        "rows_read": len(frame),
        "rows_loaded": len(df),
        "rows_rejected": len(rejects),
        "accounts": int(df["account_name"].nunique()) if not df.empty else 0,
        "date_first": str(df["created_at"].min()) if not df.empty else None,
        "date_last": str(df["created_at"].max()) if not df.empty else None,
        "html_fields_cleaned": int(flag_counts.get("html", 0)),
        "masked_counts": dict(mask_counts),
        "duplicates_dropped": dupes,
        "status_counts": df["status"].value_counts().to_dict() if not df.empty else {},
    }
    return IngestResult(df=df, rejects=rejects, warnings=warnings, stats=stats)


def ingest_file(
    path: str | Path,
    cfg: dict,
    mapping: dict | None = None,
    store: HistoryStore | None = None,
    sheet: str | None = None,
) -> IngestResult:
    """Full intake for one export file. Saves to `store` when one is given."""
    if mapping is None:
        mapping = load_column_mapping(cfg["paths"]["column_mapping"])
    frame, info = read_export(path, mapping["column_map"], sheet=sheet)
    masker = Masker.from_settings(mapping, cfg)
    known = store.latest_mrr() if store is not None else {}
    result = process_frame(frame, cfg, masker, known_mrr=known)
    result.stats.update(info)
    if result.df.empty:
        result.warnings.append("No usable rows were found in this file. Nothing was saved.")
        return result
    if store is not None:
        meta = {
            "source_file": Path(path).name,
            "file_sha256": file_sha256(path),
            "encoding": info.get("encoding"),
            "rows_read": result.stats["rows_read"],
            "rows_rejected": result.stats["rows_rejected"],
            "masked_counts": result.stats["masked_counts"],
        }
        summary = store.save_run(result.df, meta)
        result.stats.update(
            run_id=summary.run_id, tickets_new=summary.new, tickets_updated=summary.updated,
            tickets_unchanged=summary.unchanged,
        )
        result.warnings.extend(summary.warnings)
    return result


# -------------------------------------------------------------------------- CLI

def format_report(result: IngestResult) -> str:
    s = result.stats
    lines = [
        f"Ingest report: {s.get('file', '')}",
        f"  Encoding            : {s.get('encoding', '')}" + (f" (sheet {s['sheet']})" if s.get("sheet") else ""),
        f"  Rows read / loaded  : {s['rows_read']} / {s['rows_loaded']}  (rejected {s['rows_rejected']})",
        f"  Accounts            : {s['accounts']}",
        f"  Date range          : {s['date_first']}  to  {s['date_last']}",
        f"  Status counts       : {s['status_counts']}",
        f"  HTML cleaned in     : {s['html_fields_cleaned']} text field(s)",
        f"  Masked              : {s['masked_counts'] or 'nothing found'}",
    ]
    if "run_id" in s:
        lines.append(
            f"  History store run #{s['run_id']}: {s['tickets_new']} new, "
            f"{s['tickets_updated']} updated, {s['tickets_unchanged']} unchanged"
        )
    if result.rejects:
        lines.append("  Rejected rows (row number, ticket id, reason):")
        lines += [f"    row {r['row']}: {r['ticket_id'] or '(no id)'}: {r['reason']}" for r in result.rejects[:50]]
        if len(result.rejects) > 50:
            lines.append(f"    ... and {len(result.rejects) - 50} more")
    if result.warnings:
        lines.append("  Warnings:")
        lines += [f"    - {w}" for w in result.warnings]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="Clean, mask and store a weekly Freshdesk export.")
    ap.add_argument("file", help="CSV or XLSX export")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--sheet", default=None, help="Excel sheet name (default: first sheet that matches)")
    ap.add_argument("--no-save", action="store_true", help="check the file without writing to the history store")
    ap.add_argument("--out", default=None, help="write the clean, masked table to this CSV (default: output folder)")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
        store = None if args.no_save else HistoryStore(cfg["paths"]["history_db"])
        result = ingest_file(args.file, cfg, store=store, sheet=args.sheet)
    except (ConfigError, IngestError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(format_report(result))
    if not result.df.empty:
        out = Path(args.out) if args.out else Path(cfg["paths"]["output_dir"]) / f"{Path(args.file).stem}_clean.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        result.df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  Clean, masked table : {out}")
    return 0 if not result.df.empty else 1


if __name__ == "__main__":
    raise SystemExit(main())
