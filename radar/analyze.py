"""Score every account and group repeated problems: the Phase 2 pipeline.

    python -m radar.analyze                      # analyse everything in the history store
    python -m radar.analyze export.csv           # load a weekly export first, then analyse
    python -m radar.analyze export.csv --no-save # analyse the file alone, leave the history untouched
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import scoring, velocity
from .classify import Classifier, load_archetypes, ticket_text
from .clustering import build_clusters
from .config import ConfigError, load_config
from .embeddings import ModelError, embed, load_model
from .history import HistoryStore
from .ingest import IngestError, format_report, ingest_file


@dataclass
class Analysis:
    accounts: pd.DataFrame
    clusters: pd.DataFrame
    tickets: pd.DataFrame           # recent-window tickets with category, severity, cluster
    meta: dict
    notes: list[str] = field(default_factory=list)


def analyze(history: pd.DataFrame, cfg: dict, model=None, as_of=None) -> Analysis:
    """History in, scored accounts and bug/feature groups out. Nothing here touches disk."""
    if history.empty:
        raise ValueError("There are no tickets to analyse.")
    history = history.sort_values("created_at").reset_index(drop=True)
    bounds = velocity.window_bounds(history, cfg, as_of)
    window = history[(history["created_at"] >= bounds["start"]) & (history["created_at"] < bounds["end"])]
    window = window.reset_index(drop=True)

    model = model or load_model(cfg)
    classifier = Classifier(load_archetypes(cfg["paths"]["archetypes"]), model, cfg)
    texts = ticket_text(window)
    vectors = embed(model, texts)
    window = pd.concat([window, classifier.classify(texts, vectors)], axis=1)

    accounts, meta = scoring.score_accounts(history, window, cfg, classifier.general_base, as_of)

    notes: list[str] = []
    if meta["mode"] == "fallback":
        have = meta["days_before_window"]
        before = "no history before the recent window" if have == 0 else f"only {have} day(s) of history before the recent window"
        notes.append(
            f"With {before}, volume is compared over the last {cfg['velocity']['fallback_recent_days']} days "
            "against the earlier days in the data. The baseline gets more reliable every week."
        )

    pick = window["category"].isin(cfg["clustering"]["categories"]).to_numpy()
    groupable = window[pick]
    per_ticket, clusters = build_clusters(
        groupable, vectors[pick], [t for t, k in zip(texts, pick) if k], texts, cfg
    )
    window["cluster_id"] = ""
    window.loc[groupable.index, "cluster_id"] = per_ticket.to_numpy()
    names = dict(zip(clusters["cluster_id"], clusters["label"]))
    window["cluster_label"] = window["cluster_id"].map(names).fillna("")
    return Analysis(accounts=accounts, clusters=clusters, tickets=window, meta=meta, notes=notes)


def run_and_store(cfg: dict, store: HistoryStore, source_file: str | None = None, model=None, as_of=None):
    """Analyse everything in the history store and save the results for the dashboard."""
    from .results import ResultsStore

    history = store.load_tickets()
    if history.empty:
        raise ValueError("The history store is empty. Load a weekly export first.")
    result = analyze(history, cfg, model=model, as_of=as_of)
    analysis_id = ResultsStore(cfg["paths"]["history_db"]).save(result, cfg, source_file)
    return result, analysis_id


# ---------------------------------------------------------------------- output

ACCOUNT_COLS = ["account_name", "tier", "score", "mrr", "tickets_14d", "velocity_ratio", "reason"]


def write_outputs(result: Analysis, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "accounts": out_dir / "account_risk.csv",
        "clusters": out_dir / "bug_clusters.csv",
        "tickets": out_dir / "tagged_tickets.csv",
    }
    result.accounts.to_csv(files["accounts"], index=False, encoding="utf-8-sig")
    result.clusters.to_csv(files["clusters"], index=False, encoding="utf-8-sig")
    cols = ["ticket_id", "account_name", "created_at", "status", "subject", "body", "category",
            "severity", "escalation_phrases", "cluster_id", "cluster_label"]
    result.tickets[cols].to_csv(files["tickets"], index=False, encoding="utf-8-sig")
    return files


def format_summary(result: Analysis, cfg: dict) -> str:
    m = result.meta
    lines = [
        "Ticket Churn Predictor analysis",
        f"  Recent window : {m['start'].date()} to {(m['end'] - pd.Timedelta(days=1)).date()} "
        f"({m['mode']} comparison)",
        f"  Accounts      : {len(result.accounts)} scored, {len(result.tickets)} tickets in the window",
        "",
        f"  {'Account':<26}{'Tier':<9}{'Score':>6}{'MRR':>9}{'Tix':>5}{'Ratio':>7}  Reason",
    ]
    for r in result.accounts.itertuples():
        flag = "*" if r.override_applied else " "
        lines.append(f"  {r.account_name:<26}{r.tier:<9}{r.score:>5.1f}{flag}{r.mrr:>9,.0f}{r.tickets_14d:>5}{r.velocity_ratio:>7.1f}  {r.reason}")
    if result.accounts["override_applied"].any():
        lines.append("  * raised to Critical by the ticket-spike override")
    lines += ["", "  Bug and feature groups (ranked by MRR at risk)"]
    if result.clusters.empty:
        lines.append("    none")
    for c in result.clusters.itertuples():
        lines.append(f"    {c.cluster_id}  {c.tickets:>3} tickets, {c.accounts_affected} accounts, ${c.mrr_at_risk:,.0f} MRR  [{c.label}]")
    for n in result.notes:
        lines += ["", f"  Note: {n}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="Score accounts for churn risk and group repeated problems.")
    ap.add_argument("file", nargs="?", help="weekly export (CSV/XLSX) to load first; omit to use the history store")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--no-save", action="store_true", help="do not write the file into the history store; analyse it alone")
    ap.add_argument("--as-of", default=None, help="treat this date (YYYY-MM-DD) as today; default is the newest ticket")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
        store = None if (args.file and args.no_save) else HistoryStore(cfg["paths"]["history_db"])
        if args.file:
            res = ingest_file(args.file, cfg, store=store, sheet=args.sheet)
            print(format_report(res), end="\n\n")
            if res.df.empty:
                return 1
            history = res.df.copy() if args.no_save else store.load_tickets()
        else:
            history = store.load_tickets()
            if history.empty:
                print("ERROR: the history store is empty. Give the weekly export file to load.", file=sys.stderr)
                return 2
        history["created_at"] = pd.to_datetime(history["created_at"])
        result = analyze(history, cfg, as_of=args.as_of)
        saved = None
        if store is not None:
            from .results import ResultsStore

            saved = ResultsStore(cfg["paths"]["history_db"]).save(
                result, cfg, Path(args.file).name if args.file else None)
    except (ConfigError, IngestError, ModelError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(format_summary(result, cfg))
    files = write_outputs(result, Path(args.out_dir) if args.out_dir else Path(cfg["paths"]["output_dir"]))
    print("\n  Written: " + ", ".join(str(p) for p in files.values()))
    if saved is not None:
        print(f"  Results saved for the dashboard (analysis #{saved}). Start it with: python -m radar.serve")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
