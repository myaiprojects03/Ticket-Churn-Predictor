"""Local history store (SQLite) that grows with every weekly run.

Only masked text is ever written here. Re-loading the same export, or an export
that overlaps an earlier one, updates tickets in place and never duplicates them.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at            TEXT NOT NULL,
    source_file       TEXT,
    file_sha256       TEXT,
    encoding          TEXT,
    rows_read         INTEGER,
    rows_loaded       INTEGER,
    rows_rejected     INTEGER,
    tickets_new       INTEGER,
    tickets_updated   INTEGER,
    tickets_unchanged INTEGER,
    masked_counts     TEXT
);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id    TEXT PRIMARY KEY,
    account_name TEXT NOT NULL,
    mrr_value    REAL NOT NULL,
    created_at   TEXT NOT NULL,
    status       TEXT,
    subject      TEXT,
    body         TEXT,
    row_hash     TEXT NOT NULL,
    first_run_id INTEGER NOT NULL,
    last_run_id  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tickets_account_created ON tickets (account_name, created_at);
CREATE INDEX IF NOT EXISTS idx_tickets_created ON tickets (created_at);
CREATE TABLE IF NOT EXISTS account_mrr (
    run_id       INTEGER NOT NULL,
    account_name TEXT NOT NULL,
    mrr_value    REAL NOT NULL,
    PRIMARY KEY (run_id, account_name)
);
"""

_FIELDS = ["ticket_id", "account_name", "mrr_value", "created_at", "status", "subject", "body"]


@dataclass
class RunSummary:
    run_id: int
    new: int = 0
    updated: int = 0
    unchanged: int = 0
    warnings: list[str] = field(default_factory=list)


def _row_hash(row: dict) -> str:
    parts = [str(row[f]) for f in _FIELDS if f != "ticket_id"]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HistoryStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as con, con:
            con.executescript(_SCHEMA)
            con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    # ------------------------------------------------------------------ write
    def save_run(self, df: pd.DataFrame, meta: dict) -> RunSummary:
        """Store one cleaned, masked export. `df` has the internal column names."""
        records = []
        for rec in df.to_dict("records"):
            row = {f: rec.get(f) for f in _FIELDS}
            row["created_at"] = pd.Timestamp(row["created_at"]).strftime("%Y-%m-%d %H:%M:%S")
            row["mrr_value"] = float(row["mrr_value"])
            row["row_hash"] = _row_hash(row)
            records.append(row)

        with closing(self._connect()) as con, con:  # one transaction
            cur = con.execute(
                "INSERT INTO runs (run_at, source_file, file_sha256, encoding, rows_read, rows_loaded,"
                " rows_rejected, masked_counts) VALUES (?,?,?,?,?,?,?,?)",
                (
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    meta.get("source_file"),
                    meta.get("file_sha256"),
                    meta.get("encoding"),
                    meta.get("rows_read"),
                    len(records),
                    meta.get("rows_rejected"),
                    json.dumps(meta.get("masked_counts", {})),
                ),
            )
            run_id = cur.lastrowid
            summary = RunSummary(run_id=run_id)

            existing = {
                r["ticket_id"]: (r["row_hash"], r["account_name"])
                for r in con.execute("SELECT ticket_id, row_hash, account_name FROM tickets")
            }
            for row in records:
                old = existing.get(row["ticket_id"])
                if old is None:
                    summary.new += 1
                    con.execute(
                        "INSERT INTO tickets (ticket_id, account_name, mrr_value, created_at, status,"
                        " subject, body, row_hash, first_run_id, last_run_id) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (*(row[f] for f in _FIELDS), row["row_hash"], run_id, run_id),
                    )
                    continue
                if old[1] != row["account_name"]:
                    summary.warnings.append(
                        f"ticket {row['ticket_id']} moved from one account to another between exports"
                    )
                if old[0] == row["row_hash"]:
                    summary.unchanged += 1
                    con.execute("UPDATE tickets SET last_run_id=? WHERE ticket_id=?", (run_id, row["ticket_id"]))
                else:
                    summary.updated += 1
                    con.execute(
                        "UPDATE tickets SET account_name=?, mrr_value=?, created_at=?, status=?, subject=?,"
                        " body=?, row_hash=?, last_run_id=? WHERE ticket_id=?",
                        (
                            row["account_name"], row["mrr_value"], row["created_at"], row["status"],
                            row["subject"], row["body"], row["row_hash"], run_id, row["ticket_id"],
                        ),
                    )

            # MRR for each account as of this export: the value on its newest ticket.
            latest: dict[str, tuple[str, float]] = {}
            for row in records:
                cur_best = latest.get(row["account_name"])
                if cur_best is None or row["created_at"] >= cur_best[0]:
                    latest[row["account_name"]] = (row["created_at"], row["mrr_value"])
            con.executemany(
                "INSERT INTO account_mrr (run_id, account_name, mrr_value) VALUES (?,?,?)",
                [(run_id, acct, mrr) for acct, (_, mrr) in latest.items()],
            )
            con.execute(
                "UPDATE runs SET tickets_new=?, tickets_updated=?, tickets_unchanged=? WHERE run_id=?",
                (summary.new, summary.updated, summary.unchanged, run_id),
            )
        return summary

    # ------------------------------------------------------------------- read
    def load_tickets(self, since: str | None = None) -> pd.DataFrame:
        sql = "SELECT ticket_id, account_name, mrr_value, created_at, status, subject, body FROM tickets"
        params: tuple = ()
        if since:
            sql += " WHERE created_at >= ?"
            params = (since,)
        with closing(self._connect()) as con:
            df = pd.read_sql_query(sql + " ORDER BY created_at", con, params=params)
        df["created_at"] = pd.to_datetime(df["created_at"])
        return df

    def latest_mrr(self) -> dict[str, float]:
        """Most recent known MRR for each account (used to repair a missing MRR cell)."""
        sql = (
            "SELECT t.account_name, t.mrr_value FROM tickets t JOIN ("
            " SELECT account_name, MAX(created_at) AS m FROM tickets GROUP BY account_name) x"
            " ON x.account_name = t.account_name AND x.m = t.created_at"
        )
        with closing(self._connect()) as con:
            return {r["account_name"]: r["mrr_value"] for r in con.execute(sql)}

    def span(self) -> dict:
        """How much history exists. Phase 2 uses this to size the velocity baseline."""
        with closing(self._connect()) as con:
            r = con.execute(
                "SELECT COUNT(*) AS n, MIN(created_at) AS first, MAX(created_at) AS last,"
                " COUNT(DISTINCT substr(created_at,1,10)) AS days FROM tickets"
            ).fetchone()
            runs = con.execute("SELECT COUNT(*) AS n FROM runs").fetchone()["n"]
        n_days = None
        if r["first"] and r["last"]:
            n_days = (pd.Timestamp(r["last"]).normalize() - pd.Timestamp(r["first"]).normalize()).days + 1
        return {"tickets": r["n"], "first": r["first"], "last": r["last"], "calendar_days": n_days, "runs": runs}

    def runs(self) -> pd.DataFrame:
        with closing(self._connect()) as con:
            return pd.read_sql_query("SELECT * FROM runs ORDER BY run_id", con)
