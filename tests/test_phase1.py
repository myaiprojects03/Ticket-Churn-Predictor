"""Phase 1 tests: intake, cleaning, masking and the history store."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from radar.cleaning import clean_text, decode_bytes, fix_mojibake, strip_html
from radar.config import ConfigError, load_config
from radar.history import HistoryStore
from radar.ingest import IngestError, ingest_file
from radar.masking import Masker

ROOT = Path(__file__).resolve().parent.parent
# The client's sample export is private and not stored in the repository. Tests
# that need it run only when the file is placed at this path.
SAMPLE = ROOT / "sample-inputs" / "Freshdesk_Weekly_Export_Sample.csv"
needs_sample = pytest.mark.skipif(not SAMPLE.exists(), reason="client sample export not present")

HEADER = "Ticket ID,Company Name,Account MRR ($),Created Time,Status,Subject,Description\n"

# Same shape as the client's column_mapping.json, kept inline so tests need no client file.
MAPPING = {
    "source_system": "Freshdesk_Weekly_Export",
    "column_map": {
        "ticket_id": "Ticket ID",
        "account_name": "Company Name",
        "mrr_value": "Account MRR ($)",
        "created_at": "Created Time",
        "status": "Status",
        "subject": "Subject",
        "body": "Description",
    },
    "pii_masking_rules": {"mask_emails": True, "mask_phones": True, "mask_card_numbers": True},
}


@pytest.fixture()
def cfg(tmp_path):
    cfg = load_config(ROOT / "config.yaml")
    cfg["paths"]["history_db"] = str(tmp_path / "history.db")
    return cfg


@pytest.fixture()
def mapping():
    return json.loads(json.dumps(MAPPING))  # fresh copy per test


# -------------------------------------------------------------------- masking

@pytest.mark.parametrize(
    "text, kind",
    [
        ("mail s.khan@crestline.com now", "email"),
        ("Contact: j.miller@northstar.io.", "email"),
        ("ap-team@vanguardretail.com", "email"),
        ("Call 415-555-0148 if needed", "phone"),
        ("Call (415) 555-0148", "phone"),
        ("Call 415.555.0148 today", "phone"),
        ("Call +1 415 555 0148", "phone"),
        ("Call +44 20 7946 0958", "phone"),
        ("Call 4155550148", "phone"),
        ("Call 415-555-0148 ext 22", "phone"),
        ("card 4532-8891-2204-9910 ok", "card"),
        ("card 4532 8891 2204 9910 ok", "card"),
        ("card 4532889122049910 ok", "card"),
        ("amex 3782 822463 10005 ok", "card"),
    ],
)
def test_masks_personal_data(text, kind):
    out, counts = Masker().mask(text)
    assert counts[kind] == 1
    assert not re.search(r"\d{3}[-. ]\d{3,4}|@|\d{6}", out)


@pytest.mark.parametrize(
    "text",
    [
        "Created 2026-12-16 23:00:00 and closed 2026-12-18",
        "We were charged $5,400 x 2 on invoice #9921",
        "Ticket FD-48127 failed with a 504 after 60 seconds",
        "Upgrade to version 2.3.14 fixed 15% of events, 240 records, 10k rows",
        "Between 2026-12-05 and 2026-12-18 we saw 35% more tickets",
        "Rolled out on 12/16/2026 at 10:30",
    ],
)
def test_leaves_normal_numbers_alone(text):
    out, counts = Masker().mask(text)
    assert out == text and not counts


def test_card_without_valid_luhn_is_still_masked():
    out, _ = Masker().mask("4532-8891-2204-9910")  # the client's sample card fails Luhn
    assert out == "[CARD]"


def test_email_with_digits_is_one_email_not_a_phone():
    out, counts = Masker().mask("write to a4155550148@example.com")
    assert out == "write to [EMAIL]" and counts == {"email": 1}


def test_mask_switches_respected():
    m = Masker(mask_emails=False, mask_phones=True, mask_cards=False)
    out, _ = m.mask("a@b.com 415-555-0148 4532-8891-2204-9910")
    assert out == "a@b.com [PHONE] 4532-8891-2204-9910"


def test_custom_redaction_list_is_case_insensitive_and_whole_word():
    m = Masker(custom_terms=["Jane Doe", "Acme"])
    out, counts = m.mask("jane doe asked about acme. Acmeville is a town.")
    assert out == "[REDACTED] asked about [REDACTED]. Acmeville is a town."
    assert counts["custom"] == 2


def test_masking_is_idempotent():
    m = Masker()
    once, _ = m.mask("a@b.com 415-555-0148 4532-8891-2204-9910")
    twice, counts = m.mask(once)
    assert once == twice and not counts


# ------------------------------------------------------------ cleaning/encoding

def test_html_stripped_and_breaks_become_spaces():
    out, flags = clean_text("<p>Every time it crashes.<br>This is the third time.</p>")
    assert out == "Every time it crashes. This is the third time."
    assert flags["html"]


def test_entities_and_non_breaking_spaces():
    out, _ = clean_text("Tom &amp; Jerry&nbsp;Inc \u00a0 ok")
    assert out == "Tom & Jerry Inc ok"


def test_plain_text_untouched():
    out, flags = clean_text("Revenue < 5 and cost > 3")
    assert out == "Revenue < 5 and cost > 3" and not flags


def test_script_content_removed():
    out, _ = strip_html("Hello<script>alert(1)</script> world")
    assert out == "Hello world"


def test_decode_utf8_cp1252_bom_and_utf16():
    assert decode_bytes("reset link \u2014 ok".encode("utf-8")) == ("reset link \u2014 ok", "utf-8")
    text, enc = decode_bytes("reset link \u2014 caf\u00e9".encode("cp1252"))
    assert text == "reset link \u2014 caf\u00e9" and enc == "cp1252"
    assert decode_bytes(b"\xef\xbb\xbfabc")[0] == "abc"
    assert decode_bytes("abc,d\u00e9f".encode("utf-16"))[0] == "abc,d\u00e9f"
    assert decode_bytes("abc,def".encode("utf-16-le")) == ("abc,def", "utf-16-le")
    assert decode_bytes("abc,def".encode("utf-16-be")) == ("abc,def", "utf-16-be")


def test_undecodable_bytes_still_load():
    text, enc = decode_bytes(b"abc \x81 def")  # 0x81 is undefined in cp1252
    assert text.startswith("abc") and text.endswith("def") and enc in {"latin-1", "cp1252"}


def test_mojibake_repaired_only_when_safe():
    garbled = "reset link \u00e2\u20ac\u201d now"  # UTF-8 em dash read as cp1252
    assert fix_mojibake(garbled) == ("reset link \u2014 now", True)
    assert fix_mojibake("Caf\u00e9 S\u00e3o Paulo") == ("Caf\u00e9 S\u00e3o Paulo", False)


# --------------------------------------------------------------------- sample

@needs_sample
def test_sample_file_end_to_end(cfg, mapping):
    result = ingest_file(SAMPLE, cfg, mapping)
    s = result.stats
    assert (s["rows_read"], s["rows_loaded"], s["rows_rejected"], s["accounts"]) == (120, 120, 0, 10)
    assert s["status_counts"] == {"Open": 44, "Closed": 27, "Pending": 26, "Resolved": 23}
    assert s["masked_counts"] == {"email": 19, "phone": 22, "card": 5}
    assert s["date_first"].startswith("2026-12-05") and s["date_last"].startswith("2026-12-18")
    blob = " ".join(result.df["subject"] + " " + result.df["body"])
    assert "@" not in blob and "<" not in blob and "555-0" not in blob and "4532" not in blob
    assert result.df.loc[result.df.ticket_id == "FD-48101", "body"].iloc[0].endswith("This is the third time this week.")
    assert result.df.loc[result.df.account_name == "Vanguard Retail Group", "mrr_value"].eq(6200).all()


@needs_sample
def test_reload_same_file_adds_nothing(cfg, mapping):
    store = HistoryStore(cfg["paths"]["history_db"])
    first = ingest_file(SAMPLE, cfg, mapping, store)
    second = ingest_file(SAMPLE, cfg, mapping, store)
    assert (first.stats["tickets_new"], second.stats["tickets_new"]) == (120, 0)
    assert second.stats["tickets_unchanged"] == 120
    assert len(store.load_tickets()) == 120
    span = store.span()
    assert span["tickets"] == 120 and span["calendar_days"] == 14 and span["runs"] == 2


@needs_sample
def test_history_holds_no_personal_data(cfg, mapping):
    store = HistoryStore(cfg["paths"]["history_db"])
    ingest_file(SAMPLE, cfg, mapping, store)
    tickets = store.load_tickets()
    blob = " ".join(tickets["subject"] + " " + tickets["body"])
    assert "@" not in blob and "555-0" not in blob and "4532" not in blob
    raw = Path(cfg["paths"]["history_db"]).read_bytes()
    assert b"s.khan" not in raw and b"4532-8891" not in raw and b"415-555-0148" not in raw


def test_status_change_updates_in_place(cfg, mapping, tmp_path):
    store = HistoryStore(cfg["paths"]["history_db"])
    f1 = tmp_path / "w1.csv"
    f2 = tmp_path / "w2.csv"
    f1.write_text(HEADER + "T1,Acme,1000,2026-12-01 10:00,Open,Login bug,Cannot log in\n", encoding="utf-8")
    f2.write_text(HEADER + "T1,Acme,1200,2026-12-01 10:00,Resolved,Login bug,Cannot log in\n", encoding="utf-8")
    ingest_file(f1, cfg, mapping, store)
    r2 = ingest_file(f2, cfg, mapping, store)
    assert (r2.stats["tickets_new"], r2.stats["tickets_updated"]) == (0, 1)
    t = store.load_tickets()
    assert len(t) == 1 and t.iloc[0]["status"] == "Resolved" and t.iloc[0]["mrr_value"] == 1200


# ------------------------------------------------------------ messy input rules

def test_messy_export(cfg, mapping, tmp_path):
    f = tmp_path / "messy.csv"
    body = (
        HEADER
        + 'A1,  Acme   Corp ,"$1,200",2026-12-01 10:00:00,open,Crash,"<p>It crashes<br>again \u2014 call 415-555-0148</p>"\n'
        + "A2,Acme Corp,1200,not a date,Open,Bad date,text\n"
        + "A3,,1200,2026-12-02 10:00:00,Open,No account,text\n"
        + ",Acme Corp,1200,2026-12-02 10:00:00,Open,No id,text\n"
        + "A4,Beta Inc,abc,2026-12-02 10:00:00,Open,Bad mrr,text\n"
        + "A5,Beta Inc,500,2026-12-02 10:00:00,Open,,\n"
        + "A6,Beta Inc,500,2026-12-03T09:30:00+02:00,Closed,Tz stamp,ok\n"
        + "A6,Beta Inc,500,2026-12-03T09:30:00+02:00,Closed,Tz stamp,ok again\n"
    )
    f.write_bytes(body.encode("cp1252"))
    r = ingest_file(f, cfg, mapping)
    assert r.stats["encoding"] == "cp1252"
    reasons = {x["reason"] for x in r.rejects}
    assert reasons == {
        "date could not be read", "missing company name", "missing ticket id",
        "MRR missing or not a number", "no subject or description text",
    }
    assert sorted(r.df["ticket_id"]) == ["A1", "A6"]
    a1 = r.df[r.df.ticket_id == "A1"].iloc[0]
    assert a1.account_name == "Acme Corp" and a1.mrr_value == 1200 and a1.status == "Open"
    assert a1.body == "It crashes again \u2014 call [PHONE]"
    assert r.df[r.df.ticket_id == "A6"].iloc[0].body == "ok again"  # last duplicate kept
    assert r.df[r.df.ticket_id == "A6"].iloc[0].created_at == pd.Timestamp("2026-12-03 07:30:00")
    assert any("duplicate ticket id" in w for w in r.warnings)
    assert all(set(x) == {"row", "ticket_id", "reason"} for x in r.rejects)  # no ticket text in the reject list


def test_missing_mrr_filled_from_history(cfg, mapping, tmp_path):
    store = HistoryStore(cfg["paths"]["history_db"])
    f1, f2 = tmp_path / "a.csv", tmp_path / "b.csv"
    f1.write_text(HEADER + "T1,Acme,900,2026-12-01 10:00,Open,Bug,text\n", encoding="utf-8")
    f2.write_text(HEADER + "T2,Acme,,2026-12-02 10:00,Open,Bug,text\n", encoding="utf-8")
    ingest_file(f1, cfg, mapping, store)
    r = ingest_file(f2, cfg, mapping, store)
    assert r.stats["rows_rejected"] == 0
    assert store.load_tickets().set_index("ticket_id").loc["T2", "mrr_value"] == 900
    assert any("last known MRR" in w for w in r.warnings)


def test_headers_match_ignoring_case_spacing_and_bom(cfg, mapping, tmp_path):
    f = tmp_path / "h.csv"
    f.write_bytes(
        ("\ufeff  ticket id ,company  name,ACCOUNT MRR ($),created time,status,subject,description\n"
         "T1,Acme,100,2026-12-01 10:00,Open,Hi,There\n").encode("utf-8")
    )
    assert ingest_file(f, cfg, mapping).stats["rows_loaded"] == 1


def test_missing_column_gives_clear_error(cfg, mapping, tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("Ticket ID,Company Name,Subject,Description\nT1,Acme,Hi,There\n", encoding="utf-8")
    with pytest.raises(IngestError) as exc:
        ingest_file(f, cfg, mapping)
    msg = str(exc.value)
    assert "Account MRR ($)" in msg and "Created Time" in msg and "Columns found" in msg


def test_semicolon_delimited_export(cfg, mapping, tmp_path):
    f = tmp_path / "semi.csv"
    f.write_text(HEADER.replace(",", ";") + "T1;Acme;100;2026-12-01 10:00;Open;Hi;Hello, there\n", encoding="utf-8")
    r = ingest_file(f, cfg, mapping)
    assert r.stats["rows_loaded"] == 1 and r.df.iloc[0].body == "Hello, there"


def test_xlsx_export(cfg, mapping, tmp_path):
    f = tmp_path / "week.xlsx"
    pd.DataFrame(
        {
            "Ticket ID": ["X1", "X2"],
            "Company Name": ["Acme", "Acme"],
            "Account MRR ($)": [1500, 1500.0],
            "Created Time": [pd.Timestamp("2026-12-01 10:00"), pd.Timestamp("2026-12-02 11:00")],
            "Status": ["Open", "Closed"],
            "Subject": ["Hi", "Hello"],
            "Description": ["<p>Mail me at a@b.com</p>", "plain"],
        }
    ).to_excel(f, index=False)
    r = ingest_file(f, cfg, mapping)
    assert r.stats["rows_loaded"] == 2 and r.stats["masked_counts"] == {"email": 1}
    assert r.df.iloc[0].mrr_value == 1500 and r.df.iloc[0].body == "Mail me at [EMAIL]"


def test_custom_redactions_from_config(cfg, mapping, tmp_path):
    cfg["masking"]["custom_redactions"] = ["Jane Doe"]
    f = tmp_path / "c.csv"
    f.write_text(HEADER + "T1,Acme,100,2026-12-01 10:00,Open,Hi,Jane Doe from support replied\n", encoding="utf-8")
    assert ingest_file(f, cfg, mapping).df.iloc[0].body == "[REDACTED] from support replied"


def test_unsupported_and_missing_file(cfg, mapping, tmp_path):
    with pytest.raises(IngestError):
        ingest_file(tmp_path / "nope.csv", cfg, mapping)
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF")
    with pytest.raises(IngestError):
        ingest_file(pdf, cfg, mapping)


# ----------------------------------------------------------------------- config

def test_config_validation(tmp_path):
    bad = tmp_path / "c.yaml"
    bad.write_text("scoring:\n  weights: {severity: 0.5, velocity: 0.5, mrr: 0.5}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)
    bad.write_text("scoring:\n  tiers: {critical_min: 40, watch_min: 50}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_shipped_config_matches_agreed_values():
    cfg = load_config(ROOT / "config.yaml")
    assert cfg["scoring"]["weights"] == {"severity": 0.45, "velocity": 0.35, "mrr": 0.20}
    assert cfg["scoring"]["tiers"] == {"critical_min": 75, "watch_min": 45}
    assert cfg["velocity"]["spike_override_ratio"] == 3.0
