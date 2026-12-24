"""Phase 3 checks: saved results, Excel action pack, dashboard server.

Uses the word-hashing stand-in model from the Phase 2 tests, so no model files are needed.
"""
from __future__ import annotations

import io
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from radar import analyze as analyze_mod
from radar import report
from radar.config import load_config
from radar.results import ResultsStore
from radar.server import apply_filters, create_app
from test_phase1 import MAPPING
from test_phase2 import ARCHETYPES, FakeModel, spread, tickets

HEADER = "Ticket ID,Company Name,Account MRR ($),Created Time,Status,Subject,Description\n"


# ---------------------------------------------------------------------- helpers

@pytest.fixture()
def cfg_file(tmp_path):
    (tmp_path / "arch.json").write_text(json.dumps(ARCHETYPES), encoding="utf-8")
    (tmp_path / "mapping.json").write_text(json.dumps(MAPPING), encoding="utf-8")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "paths:\n  archetypes: arch.json\n  column_mapping: mapping.json\n  history_db: data/h.db\n"
        "classifier:\n  min_similarity: 0.3\n", encoding="utf-8")
    return cfg


@pytest.fixture()
def cfg(cfg_file):
    return load_config(cfg_file)


def sample_history():
    rows = spread("Angry Co", [(d, 1) for d in range(0, 14)], subject="Billing",
                  body="billed twice invoice refund charge cancel subscription", mrr=5000)
    rows += spread("Quiet Co", [(d, 1) for d in range(0, 14, 3)], mrr=800)
    rows += spread("Bug Co", [(d, 1) for d in range(0, 8)], subject="Export",
                   body="export timeout error failing broken", mrr=3000)
    rows += spread("Burst Co", [(12, 3), (13, 3)], status="Closed", mrr=9000)
    return tickets(rows)


@pytest.fixture()
def analysis(cfg):
    return analyze_mod.analyze(sample_history(), cfg, model=FakeModel())


def csv_bytes(n=20, name="Upload Co", extra=""):
    lines = [
        f'FD-{i},{name},2500,2026-12-{1 + i % 14:02d} 10:00,Open,Export timeout,'
        f'"export timeout error failing broken {extra}"'
        for i in range(n)
    ]
    return (HEADER + "\n".join(lines) + "\n").encode("utf-8")


@pytest.fixture()
def client(cfg_file):
    app = create_app(cfg_file, model_loader=lambda: FakeModel())
    return TestClient(app)


# ----------------------------------------------------------------- results store

def test_results_round_trip(cfg, analysis, tmp_path):
    store = ResultsStore(tmp_path / "r.db")
    assert store.load() is None
    aid = store.save(analysis, cfg, "week1.csv")
    data = store.load(aid)
    assert data["run"]["source_file"] == "week1.csv"
    assert data["run"]["settings"]["weights"]["severity"] == 0.45
    assert list(data["accounts"]["account_name"]) == list(analysis.accounts["account_name"])
    assert data["accounts"]["spike"].dtype == bool
    assert data["accounts"]["score"].tolist() == analysis.accounts["score"].tolist()
    assert len(data["tickets"]) == len(analysis.tickets)
    assert pd.api.types.is_datetime64_any_dtype(data["tickets"]["created_at"])
    assert data["run"]["has_previous"] is False
    assert data["accounts"]["score_change"].isna().all()


def test_second_run_shows_change_since_the_first(cfg, analysis, tmp_path):
    store = ResultsStore(tmp_path / "r.db")
    store.save(analysis, cfg, "week1.csv")
    later = analysis.accounts.copy()
    later.loc[later["account_name"] == "Quiet Co", "score"] += 12.5
    analysis.accounts = later
    aid2 = store.save(analysis, cfg, "week2.csv")
    data = store.load()
    assert data["run"]["analysis_id"] == aid2 and data["run"]["has_previous"]
    a = data["accounts"].set_index("account_name")
    assert a.loc["Quiet Co", "score_change"] == pytest.approx(12.5)
    assert a.loc["Angry Co", "score_change"] == 0
    assert store.latest_id() == aid2 and len(store.runs()) == 2


# ----------------------------------------------------------------------- filters

@pytest.fixture()
def saved(cfg, analysis, tmp_path):
    store = ResultsStore(tmp_path / "r.db")
    store.save(analysis, cfg, "w.csv")
    return store.load()


def test_filters_by_tier_mrr_and_search(saved):
    allacc = apply_filters(saved)["accounts"]
    assert len(allacc) == len(saved["accounts"])
    crit = apply_filters(saved, tier="Critical")["accounts"]
    assert set(crit["tier"]) == {"Critical"}
    rich = apply_filters(saved, mrr_min=4000)["accounts"]
    assert (rich["mrr"] >= 4000).all() and len(rich) < len(allacc)
    assert list(apply_filters(saved, q="quiet")["accounts"]["account_name"]) == ["Quiet Co"]
    assert apply_filters(saved, tier="Critical,Watch")["accounts"]["tier"].isin(["Critical", "Watch"]).all()
    assert apply_filters(saved, q="no such account")["accounts"].empty


def test_cluster_filter_and_recalculated_cluster_totals(saved):
    cid = saved["clusters"].iloc[0]["cluster_id"]
    f = apply_filters(saved, cluster=cid)
    members = set(saved["tickets"].loc[saved["tickets"]["cluster_id"] == cid, "account_name"])
    assert set(f["accounts"]["account_name"]) == members
    # narrow further: cluster totals now only count the accounts that remain
    only_rich = apply_filters(saved, mrr_min=4500)
    for c in only_rich["clusters"]:
        accts = set(only_rich["tickets"].loc[only_rich["tickets"]["cluster_id"] == c["cluster_id"], "account_name"])
        assert c["accounts_affected"] == len(accts)
        assert c["mrr_at_risk"] == pytest.approx(
            only_rich["accounts"].set_index("account_name").loc[list(accts), "mrr"].sum())


# ------------------------------------------------------------------------- excel

def open_pack(analysis):
    blob = report.build_workbook(analysis.accounts, analysis.clusters, analysis.tickets)
    return load_workbook(io.BytesIO(blob))


def test_workbook_has_the_three_agreed_tabs_and_columns(analysis):
    wb = open_pack(analysis)
    assert wb.sheetnames == ["At_Risk_Accounts", "Top_Bug_Clusters", "Tagged_Tickets"]
    ws = wb["At_Risk_Accounts"]
    assert [c.value for c in ws[1]] == ["Account", "Risk Tier", "Risk Score", "MRR ($)", "Tickets (14 days)",
                                        "Velocity Ratio", "Main Reason"]
    assert [c.value for c in wb["Top_Bug_Clusters"][1]][1:] == [
        "Cluster Label", "Tickets", "Affected Accounts", "MRR at Risk ($)", "Sample Quote"]
    heads = [c.value for c in wb["Tagged_Tickets"][1]]
    assert "Predicted Category" in heads and "Cluster" in heads
    assert ws.max_row == len(analysis.accounts) + 1
    assert wb["Tagged_Tickets"].max_row == len(analysis.tickets) + 1


def test_workbook_has_frozen_headers_filters_and_tier_colours(analysis):
    wb = open_pack(analysis)
    for ws in wb.worksheets:
        assert ws.freeze_panes and ws.freeze_panes.endswith("2")
        assert ws.auto_filter.ref
    ws = wb["At_Risk_Accounts"]
    colours = {}
    for row in range(2, ws.max_row + 1):
        cell = ws.cell(row=row, column=2)
        colours.setdefault(cell.value, set()).add(cell.fill.start_color.rgb)
    assert all(len(v) == 1 for v in colours.values())
    assert len({next(iter(v)) for v in colours.values()}) == len(colours)      # one colour per tier
    tiers_in_order = [ws.cell(row=r, column=2).value for r in range(2, ws.max_row + 1)]
    rank = {"Critical": 0, "Watch": 1, "Healthy": 2}
    assert tiers_in_order == sorted(tiers_in_order, key=rank.get)               # worst first


def test_workbook_never_turns_ticket_text_into_formulas(analysis):
    analysis.tickets.loc[analysis.tickets.index[0], "subject"] = '=HYPERLINK("http://evil.example","x")'
    analysis.tickets.loc[analysis.tickets.index[1], "body"] = "+cmd|' /C calc'!A0"
    analysis.accounts.loc[0, "reason"] = "@SUM(1+1)"
    wb = open_pack(analysis)
    for ws in wb.worksheets:
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, str) and cell.value[:1] in "=+-@":
                    assert cell.data_type == "s", (ws.title, cell.coordinate)
    assert wb["At_Risk_Accounts"]["G2"].data_type == "s"


# ---------------------------------------------------------------------- dashboard

def test_dashboard_is_empty_before_the_first_upload(client):
    assert client.get("/api/summary").json() == {"empty": True}
    assert client.get("/api/view").json()["accounts"] == []
    assert client.get("/api/export.xlsx").status_code == 404
    page = client.get("/")
    assert page.status_code == 200 and "Ticket Churn Predictor" in page.text


def test_upload_then_browse_and_download(client):
    r = client.post("/api/upload", content=csv_bytes(), headers={"X-Filename": "week 1.csv"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] and body["rows_loaded"] == 20 and body["accounts"] == 1

    s = client.get("/api/summary").json()
    assert not s["empty"] and s["totals"]["accounts"] == 1
    assert set(s["tiers"]) == {"Critical", "Watch", "Healthy"}
    assert s["run"]["source_file"] == "week 1.csv"

    v = client.get("/api/view", params={"tier": "Critical,Watch,Healthy"}).json()
    assert v["shown"] == v["total"] == 1
    name = v["accounts"][0]["account_name"]
    d = client.get(f"/api/accounts/{name}").json()
    assert d["account"]["account_name"] == name and len(d["tickets"]) == 20
    assert d["settings"]["weights"]["velocity"] == 0.35
    assert client.get("/api/accounts/Nobody").status_code == 404

    x = client.get("/api/export.xlsx")
    assert x.status_code == 200
    assert "Weekly_CS_Action_Pack.xlsx" in x.headers["content-disposition"]
    assert load_workbook(io.BytesIO(x.content)).sheetnames == ["At_Risk_Accounts", "Top_Bug_Clusters", "Tagged_Tickets"]


def test_second_upload_adds_a_comparison(client):
    client.post("/api/upload", content=csv_bytes(name="Upload Co"), headers={"X-Filename": "a.csv"})
    client.post("/api/upload", content=csv_bytes(name="Upload Co", extra="again"), headers={"X-Filename": "b.csv"})
    s = client.get("/api/summary").json()
    assert s["run"]["has_previous"]
    acc = client.get("/api/view").json()["accounts"][0]
    assert acc["score_change"] is not None


@pytest.mark.parametrize("name,body,fragment", [
    ("notes.txt", b"hello", "CSV or XLSX"),
    ("empty.csv", b"", "empty"),
    ("wrong.csv", b"foo,bar\n1,2\n", "missing expected column"),
])
def test_bad_uploads_get_a_clear_message(client, name, body, fragment):
    r = client.post("/api/upload", content=body, headers={"X-Filename": name})
    assert r.status_code == 400
    assert fragment in r.json()["error"]
    assert client.get("/api/summary").json() == {"empty": True}        # nothing half-saved


def test_upload_path_tricks_are_ignored(client):
    r = client.post("/api/upload", content=csv_bytes(), headers={"X-Filename": "..%2F..%2Fevil.csv"})
    assert r.status_code == 200
    assert client.get("/api/summary").json()["run"]["source_file"] == "evil.csv"


def test_only_this_computer_may_use_it_and_security_headers_are_set(client):
    ok = client.get("/api/summary")
    assert ok.headers["content-security-policy"].startswith("default-src 'self'")
    assert ok.headers["x-content-type-options"] == "nosniff"
    assert ok.headers["cache-control"] == "no-store"
    assert client.get("/api/summary", headers={"Host": "evil.example.com"}).status_code == 400


def test_no_inline_script_or_style_in_the_page(client):
    html = client.get("/").text
    assert "<script>" not in html and "style=" not in html
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/app.css").status_code == 200
    assert "https://" not in html and "http://" not in html.replace("http://www.w3.org", "")   # works offline
