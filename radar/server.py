"""Local web dashboard (FastAPI). Listens on this computer only; nothing leaves it."""
from __future__ import annotations

import tempfile
import threading
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import report
from .analyze import run_and_store
from .config import ConfigError, load_config
from .embeddings import ModelError, load_model
from .history import HistoryStore
from .ingest import IngestError, ingest_file
from .results import ResultsStore

WEB_DIR = Path(__file__).parent / "web"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
TIERS = ("Critical", "Watch", "Healthy")


# ------------------------------------------------------------------- filtering

def apply_filters(data: dict, tier: str | None = None, cluster: str | None = None,
                  mrr_min: float | None = None, mrr_max: float | None = None,
                  q: str | None = None) -> dict:
    """Narrow the saved results to the chosen tier, cluster theme, MRR range and search text.

    Clusters are recalculated for the accounts that remain, so their ticket counts,
    affected accounts and MRR at risk always match what the table shows."""
    acc, tickets, clusters = data["accounts"], data["tickets"], data["clusters"]
    keep = pd.Series(True, index=acc.index)
    if tier:
        wanted = {t.strip() for t in tier.split(",") if t.strip()}
        keep &= acc["tier"].isin(wanted)
    if mrr_min is not None:
        keep &= acc["mrr"] >= mrr_min
    if mrr_max is not None:
        keep &= acc["mrr"] <= mrr_max
    if q:
        keep &= acc["account_name"].str.contains(q.strip(), case=False, regex=False)
    if cluster:
        in_cluster = set(tickets.loc[tickets["cluster_id"] == cluster, "account_name"])
        keep &= acc["account_name"].isin(in_cluster)
    acc = acc[keep]
    names = set(acc["account_name"])
    tk = tickets[tickets["account_name"].isin(names)]
    rows = []
    mrr = acc.set_index("account_name")["mrr"]
    for c in clusters.itertuples():
        t = tk[tk["cluster_id"] == c.cluster_id]
        if t.empty:
            continue
        accts = set(t["account_name"])
        rows.append({
            "cluster_id": c.cluster_id, "label": c.label, "category": c.category,
            "tickets": int(len(t)), "accounts_affected": len(accts),
            "mrr_at_risk": float(mrr.reindex(list(accts)).sum()),
            "open_tickets": int(t["status"].str.lower().isin(["open", "pending"]).sum()),
            "sample_quote": c.sample_quote,
            "last_seen": c.last_seen.isoformat(),
        })
    rows.sort(key=lambda r: (-r["mrr_at_risk"], -r["tickets"]))
    return {"accounts": acc, "tickets": tk, "clusters": rows}


def _clean(df: pd.DataFrame) -> list[dict]:
    out = df.astype(object).where(pd.notna(df), None)
    return out.to_dict("records")


# ------------------------------------------------------------------------ app

def create_app(config_path: str | Path = "config.yaml", model_loader=None) -> FastAPI:
    cfg = load_config(config_path)
    history = HistoryStore(cfg["paths"]["history_db"])
    results = ResultsStore(cfg["paths"]["history_db"])
    loader = model_loader or (lambda: load_model(cfg))
    busy = threading.Lock()

    app = FastAPI(title="Ticket Churn Predictor", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])

    @app.middleware("http")
    async def headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        return resp

    def current() -> dict | None:
        return results.load()

    # ------------------------------------------------------------------ pages
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html", media_type="text/html")

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    # -------------------------------------------------------------------- API
    @app.get("/api/summary")
    def summary():
        data = current()
        if data is None:
            return {"empty": True}
        acc, run = data["accounts"], data["run"]
        tiers = {}
        for t in TIERS:
            sub = acc[acc["tier"] == t]
            tiers[t] = {"accounts": int(len(sub)), "mrr": float(sub["mrr"].sum())}
        return {
            "empty": False,
            "run": run,
            "tiers": tiers,
            "totals": {
                "accounts": int(len(acc)),
                "tickets": int(run["tickets_in_window"]),
                "mrr": float(acc["mrr"].sum()),
                "spikes": int(acc["spike"].sum()),
                "overrides": int(acc["override_applied"].sum()),
                "clusters": int(len(data["clusters"])),
                "mrr_max": float(acc["mrr"].max()) if len(acc) else 0.0,
            },
            "cluster_options": [
                {"cluster_id": r.cluster_id, "label": r.label} for r in data["clusters"].itertuples()
            ],
        }

    @app.get("/api/view")
    def view(tier: str | None = None, cluster: str | None = None, mrr_min: float | None = None,
             mrr_max: float | None = None, q: str | None = None):
        data = current()
        if data is None:
            return {"empty": True, "accounts": [], "clusters": []}
        f = apply_filters(data, tier, cluster, mrr_min, mrr_max, q)
        acc = f["accounts"].copy()
        acc["_t"] = acc["tier"].map({t: i for i, t in enumerate(TIERS)})
        acc = acc.sort_values(["_t", "score", "mrr"], ascending=[True, False, False]).drop(columns="_t")
        return {
            "empty": False,
            "accounts": _clean(acc),
            "clusters": f["clusters"],
            "shown": int(len(acc)),
            "total": int(len(data["accounts"])),
        }

    @app.get("/api/accounts/{name}")
    def account(name: str):
        data = current()
        if data is None:
            raise HTTPException(404, "No analysis has been run yet.")
        acc = data["accounts"]
        row = acc[acc["account_name"] == name]
        if row.empty:
            raise HTTPException(404, "Account not found in the latest analysis.")
        tk = data["tickets"]
        tk = tk[tk["account_name"] == name].sort_values("created_at", ascending=False)
        tk = tk.assign(created_at=tk["created_at"].dt.strftime("%Y-%m-%d %H:%M"))
        mix = tk["category"].value_counts().to_dict()
        return {
            "account": _clean(row)[0],
            "tickets": _clean(tk[["ticket_id", "created_at", "status", "subject", "body", "category",
                                  "severity", "escalation_phrases", "cluster_id", "cluster_label"]]),
            "category_mix": mix,
            "settings": data["run"]["settings"],
        }

    @app.get("/api/export.xlsx")
    def export():
        data = current()
        if data is None:
            raise HTTPException(404, "No analysis has been run yet.")
        blob = report.build_workbook(data["accounts"], data["clusters"], data["tickets"])
        return Response(
            blob,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{report.FILENAME}"'},
        )

    @app.post("/api/upload")
    async def upload(request: Request):
        name = Path(unquote(request.headers.get("x-filename", ""))).name
        if Path(name).suffix.lower() not in (".csv", ".xlsx"):
            raise HTTPException(400, "Please choose a CSV or XLSX export from Freshdesk.")
        size = int(request.headers.get("content-length") or 0)
        if size > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "That file is larger than 50 MB.")
        body = await request.body()
        if not body or len(body) > MAX_UPLOAD_BYTES:
            raise HTTPException(400, "The file is empty or too large.")
        return process_upload(name, body)

    def process_upload(name: str, body: bytes):
        if not busy.acquire(blocking=False):
            raise HTTPException(409, "An analysis is already running. Please wait for it to finish.")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / name
                path.write_bytes(body)
                try:
                    ingest = ingest_file(path, cfg, store=history)
                except IngestError as exc:
                    raise HTTPException(400, str(exc)) from None
            if ingest.df.empty:
                raise HTTPException(400, "No usable rows were found in this file. " + " ".join(ingest.warnings))
            try:
                result, aid = run_and_store(cfg, history, source_file=name, model=loader())
            except ModelError as exc:
                raise HTTPException(500, str(exc)) from None
            s = ingest.stats
            return {
                "ok": True,
                "analysis_id": aid,
                "file": name,
                "rows_read": s["rows_read"], "rows_loaded": s["rows_loaded"], "rows_rejected": s["rows_rejected"],
                "tickets_new": s.get("tickets_new"), "tickets_updated": s.get("tickets_updated"),
                "masked": s.get("masked_counts", {}),
                "accounts": len(result.accounts),
                "rejects": ingest.rejects[:25],
                "warnings": ingest.warnings,
            }
        finally:
            busy.release()

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    return app


def get_app() -> FastAPI:  # pragma: no cover - used by `uvicorn --factory`
    return create_app("config.yaml")
