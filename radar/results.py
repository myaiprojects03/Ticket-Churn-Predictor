"""Saved analysis results, so the dashboard opens instantly after the first run.

Lives in the same local SQLite file as the ticket history. Only masked text is stored.
Every analysis keeps its own copy, which lets the dashboard show how an account moved
since the previous run.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

from .analyze import Analysis

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analysis_runs (
    analysis_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL,
    source_file      TEXT,
    window_start     TEXT,
    window_end       TEXT,
    mode             TEXT,
    notes            TEXT,
    settings         TEXT,
    tickets_in_window INTEGER,
    accounts_scored  INTEGER
);
"""
_TABLES = {"accounts": "analysis_accounts", "clusters": "analysis_clusters", "tickets": "analysis_tickets"}
_BOOL_COLS = ["override_applied", "spike", "no_prior_history"]
_DATE_COLS = {"clusters": ["first_seen", "last_seen"], "tickets": ["created_at"]}


class ResultsStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as con:
            con.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    # ------------------------------------------------------------------ write
    def save(self, result: Analysis, cfg: dict, source_file: str | None = None) -> int:
        m = result.meta
        settings = {
            "weights": cfg["scoring"]["weights"],
            "tiers": cfg["scoring"]["tiers"],
            "status_weights": cfg["scoring"]["status_weights"],
            "window_days": cfg["velocity"]["window_days"],
            "spike_ratio": cfg["velocity"]["spike_override_ratio"],
            "spike_min_tickets": cfg["velocity"]["spike_override_min_tickets"],
        }
        with closing(self._connect()) as con:
            cur = con.execute(
                "INSERT INTO analysis_runs (created_at, source_file, window_start, window_end, mode, notes,"
                " settings, tickets_in_window, accounts_scored) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    datetime.now().isoformat(timespec="seconds"), source_file,
                    m["start"].isoformat(), (m["end"] - pd.Timedelta(days=1)).date().isoformat(), m["mode"],
                    json.dumps(result.notes), json.dumps(settings), len(result.tickets), len(result.accounts),
                ),
            )
            aid = cur.lastrowid
            frames = {
                "accounts": result.accounts,
                "clusters": result.clusters,
                "tickets": result.tickets[
                    ["ticket_id", "account_name", "created_at", "status", "subject", "body", "category",
                     "severity", "escalation_phrases", "cluster_id", "cluster_label"]
                ],
            }
            for key, frame in frames.items():
                out = frame.copy()
                for col in _DATE_COLS.get(key, []):
                    out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%dT%H:%M:%S")
                out.insert(0, "analysis_id", aid)
                out.to_sql(_TABLES[key], con, if_exists="append", index=False)
            con.commit()
        return int(aid)

    # ------------------------------------------------------------------- read
    def runs(self) -> pd.DataFrame:
        with closing(self._connect()) as con:
            return pd.read_sql_query("SELECT * FROM analysis_runs ORDER BY analysis_id DESC", con)

    def latest_id(self) -> int | None:
        with closing(self._connect()) as con:
            row = con.execute("SELECT MAX(analysis_id) AS m FROM analysis_runs").fetchone()
        return row["m"]

    def _frame(self, con, key: str, aid: int) -> pd.DataFrame:
        df = pd.read_sql_query(f"SELECT * FROM {_TABLES[key]} WHERE analysis_id = ?", con, params=(aid,))
        df = df.drop(columns="analysis_id")
        for col in _BOOL_COLS:
            if col in df:
                df[col] = df[col].astype(bool)
        for col in _DATE_COLS.get(key, []):
            df[col] = pd.to_datetime(df[col])
        return df

    def load(self, analysis_id: int | None = None) -> dict | None:
        """The newest analysis (or a chosen one) as DataFrames plus run details, or None."""
        aid = analysis_id or self.latest_id()
        if aid is None:
            return None
        with closing(self._connect()) as con:
            run = con.execute("SELECT * FROM analysis_runs WHERE analysis_id = ?", (aid,)).fetchone()
            if run is None:
                return None
            accounts = self._frame(con, "accounts", aid)
            clusters = self._frame(con, "clusters", aid)
            tickets = self._frame(con, "tickets", aid)
            prev = con.execute(
                "SELECT MAX(analysis_id) AS m FROM analysis_runs WHERE analysis_id < ?", (aid,)
            ).fetchone()["m"]
            prev_accounts = self._frame(con, "accounts", prev)[["account_name", "tier", "score"]] if prev else None
        if prev_accounts is not None:
            prev_accounts = prev_accounts.rename(columns={"tier": "previous_tier", "score": "previous_score"})
            accounts = accounts.merge(prev_accounts, on="account_name", how="left")
            accounts["score_change"] = (accounts["score"] - accounts["previous_score"]).round(1)
        else:
            accounts["previous_tier"] = None
            accounts["previous_score"] = None
            accounts["score_change"] = None
        info = dict(run)
        info["notes"] = json.loads(info["notes"] or "[]")
        info["settings"] = json.loads(info["settings"] or "{}")
        info["has_previous"] = prev is not None
        return {"run": info, "accounts": accounts, "clusters": clusters, "tickets": tickets}
