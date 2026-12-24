"""Phase 2 checks: classification, velocity and spike override, scoring, clustering.

Most tests use a tiny stand-in for the embedding model (word hashing) so they run in
a second and need no model files. One end-to-end test uses the real local model and
the client sample; it is skipped when either is missing.
"""
from __future__ import annotations

import hashlib
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from radar import analyze as analyze_mod
from radar import clustering, scoring, velocity
from radar.classify import GENERAL, ArchetypeError, Classifier, load_archetypes, ticket_text
from radar.config import ConfigError, load_config

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "sample-inputs" / "Freshdesk_Weekly_Export_Sample.csv"


# ------------------------------------------------------------------ test helpers

class FakeModel:
    """Word-hashing embeddings: texts that share words are close. Deterministic, no files."""

    DIM = 128

    def get_sentence_embedding_dimension(self):
        return self.DIM

    def encode(self, texts, **_):
        out = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, zlib.crc32(w.encode()) % self.DIM] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


ARCHETYPES = {
    "archetypes": [
        {"category": "Billing_Dispute", "weight": 1.35,
         "escalation_keywords": ["cancel subscription", "refund", "overcharged"],
         "prototype_phrases": ["billed twice invoice refund charge", "invoice overcharged payment dispute"]},
        {"category": "Repeated_Bug", "weight": 1.25,
         "escalation_keywords": ["still broken", "crash"],
         "prototype_phrases": ["export timeout error failing broken", "sync failing records missing"]},
        {"category": "Missing_Feature", "weight": 0.95,
         "escalation_keywords": ["dealbreaker"],
         "prototype_phrases": ["need permissions feature roadmap audit logs"]},
        {"category": GENERAL, "weight": 0.25, "escalation_keywords": [],
         "prototype_phrases": ["how do I add viewer seat question", "thanks great work"]},
    ]
}


@pytest.fixture()
def cfg(tmp_path):
    arch = tmp_path / "arch.json"
    arch.write_text(json.dumps(ARCHETYPES), encoding="utf-8")
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("paths:\n  archetypes: arch.json\nclassifier:\n  min_similarity: 0.3\n", encoding="utf-8")
    return load_config(cfg_file)


@pytest.fixture()
def classifier(cfg):
    return Classifier(load_archetypes(cfg["paths"]["archetypes"]), FakeModel(), cfg)


def tickets(rows):
    """rows: (account, day, status, subject, body, mrr). Days are offsets from 2026-12-01."""
    base = pd.Timestamp("2026-12-01")
    return pd.DataFrame(
        [
            {"ticket_id": f"T{i}", "account_name": a, "mrr_value": m,
             "created_at": base + pd.Timedelta(days=d, hours=9), "status": st, "subject": s, "body": b}
            for i, (a, d, st, s, b, m) in enumerate(rows)
        ]
    )


def classified(df, classifier):
    texts = ticket_text(df)
    return pd.concat([df.reset_index(drop=True), classifier.classify(texts)], axis=1)


# --------------------------------------------------------------------- config

def test_new_config_values_are_checked(tmp_path):
    def build(text):
        f = tmp_path / "c.yaml"
        f.write_text(text, encoding="utf-8")
        return load_config(f)

    assert load_config(ROOT / "config.yaml")["scoring"]["status_weights"]["closed"] == 0.5
    with pytest.raises(ConfigError):
        build("scoring:\n  status_weights: {closed: 1.5}\n")
    with pytest.raises(ConfigError):
        build("scoring:\n  severity: {ticket_impact: 0}\n")
    with pytest.raises(ConfigError):
        build("clustering:\n  distance_threshold: 5\n")


def test_client_agreed_values_are_in_config():
    cfg = load_config(ROOT / "config.yaml")
    assert cfg["scoring"]["weights"] == {"severity": 0.45, "velocity": 0.35, "mrr": 0.20}
    assert cfg["scoring"]["status_weights"] == {"open": 1.0, "pending": 1.0, "closed": 0.5, "resolved": 0.5}
    assert cfg["scoring"]["status_exempt_categories"] == ["Missing_Feature"]
    assert cfg["velocity"]["spike_override_ratio"] == 3.0
    assert cfg["velocity"]["spike_override_min_tickets"] == 5
    assert cfg["velocity"]["fallback_recent_days"] == 5


# ------------------------------------------------------------------ classifying

def test_archetype_file_problems_are_reported(tmp_path):
    with pytest.raises(ArchetypeError):
        load_archetypes(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ArchetypeError):
        load_archetypes(bad)
    no_general = tmp_path / "ng.json"
    no_general.write_text(json.dumps({"archetypes": ARCHETYPES["archetypes"][:3]}), encoding="utf-8")
    with pytest.raises(ArchetypeError, match="Low_Risk_General"):
        load_archetypes(no_general)


def test_escalation_phrases_match_case_and_endings(classifier):
    out = classifier.classify([
        "Please REFUND us, the app CRASHES daily",
        "We were overcharged and want to cancel subscription",
        "nothing alarming here at all",
    ])
    assert set(out.loc[0, "escalation_phrases"].split("; ")) == {"refund", "crash"}
    assert out.loc[1, "escalation_hits"] == 2
    assert out.loc[2, "escalation_hits"] == 0


def test_category_and_severity_follow_the_weights(classifier):
    out = classifier.classify([
        "billed twice on the invoice, charge looks wrong",
        "how do I add a viewer seat",
    ])
    assert out.loc[0, "category"] == "Billing_Dispute"
    assert out.loc[1, "category"] == GENERAL
    assert out.loc[0, "severity"] > out.loc[1, "severity"]
    assert out.loc[1, "severity"] == pytest.approx(0.25 / 1.35, abs=1e-3)


def test_escalation_bonus_is_capped(classifier):
    mild = classifier.classify(["export timeout error failing"])
    loud = classifier.classify(["export timeout error failing, still broken, crash, refund, overcharged, cancel subscription"])
    assert loud.loc[0, "severity"] >= mild.loc[0, "severity"]
    assert loud.loc[0, "severity"] <= 1.0
    base = 1.25 / 1.35
    cap = classifier.bonus_cap
    # a repeated-bug ticket can never exceed its base plus the cap
    rb = classifier.classify(["export timeout error failing still broken crash"])
    assert rb.loc[0, "severity"] <= min(1.0, base + cap) + 1e-9


def test_weak_resemblance_counts_as_general(classifier):
    out = classifier.classify(["zebra giraffe okapi"])      # shares no words with anything
    assert out.loc[0, "category"] == GENERAL


# --------------------------------------------------------------------- velocity

def spread(account, per_day, status="Open", subject="Question", body="how do I add a viewer seat", mrr=1000):
    rows = []
    for d, n in per_day:
        rows += [(account, d, status, subject, body, mrr)] * n
    return rows


def test_thin_history_uses_the_fallback_and_flags_a_burst(cfg):
    # 14 days of data and nothing before the window, so the fallback applies.
    # A: 3 tickets early, then 8 in the last 3 days -> 1.6/day against the 0.5/day floor = 3.2x.
    rows = spread("A", [(0, 1), (2, 1), (4, 1), (11, 3), (12, 3), (13, 2)])
    rows += spread("B", [(d, 1) for d in range(0, 14, 2)])                 # steady
    out, meta = velocity.compute(tickets(rows), cfg)
    assert meta["mode"] == "fallback"
    a = out.set_index("account_name")
    assert a.loc["A", "spike"] and a.loc["A", "velocity_ratio"] >= 3
    assert not a.loc["B", "spike"]
    assert a.loc["A", "tickets_14d"] == 11


def test_no_history_and_enough_tickets_is_a_spike(cfg):
    rows = spread("Newcomer", [(d, 3) for d in (12, 13)])       # 6 tickets, nothing earlier
    rows += spread("Old", [(d, 1) for d in range(0, 14)])
    out, _ = velocity.compute(tickets(rows), cfg)
    a = out.set_index("account_name")
    assert a.loc["Newcomer", "spike"] and a.loc["Newcomer", "no_prior_history"]
    assert a.loc["Newcomer", "velocity_score"] == 1.0
    assert not a.loc["Old", "spike"]


def test_tiny_accounts_do_not_trigger_the_override(cfg):
    rows = spread("Tiny", [(13, 4)]) + spread("Old", [(d, 1) for d in range(0, 14)])   # 4 < 5 tickets
    out, _ = velocity.compute(tickets(rows), cfg)
    t = out.set_index("account_name").loc["Tiny"]
    assert not t.spike
    assert t.velocity_score < 1.0           # and it barely registers in the score


def test_status_does_not_matter_for_the_spike_check(cfg):
    closed = spread("C", [(13, 6)], status="Closed")
    old = spread("Old", [(d, 1) for d in range(0, 14)])
    out, _ = velocity.compute(tickets(closed + old), cfg)
    assert out.set_index("account_name").loc["C", "spike"]


def test_standard_comparison_once_history_has_built_up(cfg):
    # 60 days of history; account "Hot" runs 1 ticket/week and then 8 in the last 14 days.
    rows = spread("Hot", [(d, 1) for d in range(0, 46, 7)]) + spread("Hot", [(55, 4), (58, 4)])
    rows += spread("Calm", [(d, 1) for d in range(0, 60, 4)])
    rows += spread("Gen", [(0, 1), (59, 1)])
    out, meta = velocity.compute(tickets(rows), cfg)
    assert meta["mode"] == "standard"
    a = out.set_index("account_name")
    assert a.loc["Hot", "spike"] and a.loc["Hot", "velocity_ratio"] >= 3
    assert not a.loc["Calm", "spike"]


def test_spike_override_can_be_switched_off(cfg):
    cfg["velocity"]["spike_override_enabled"] = False
    rows = spread("Newcomer", [(13, 8)]) + spread("Old", [(d, 1) for d in range(0, 14)])
    out, _ = velocity.compute(tickets(rows), cfg)
    assert not out.set_index("account_name").loc["Newcomer", "spike"]


# ---------------------------------------------------------------------- scoring

def run_scoring(df, classifier, cfg):
    bounds = velocity.window_bounds(df, cfg)
    win = df[(df["created_at"] >= bounds["start"]) & (df["created_at"] < bounds["end"])]
    win = classified(win.reset_index(drop=True), classifier)
    return scoring.score_accounts(df, win, cfg, classifier.general_base)


def test_closed_tickets_weigh_half_of_open(classifier, cfg):
    angry = "billed twice invoice refund charge"
    open_rows = spread("O", [(d, 1) for d in range(0, 6)], status="Open", subject="Billing", body=angry, mrr=2000)
    shut_rows = spread("S", [(d, 1) for d in range(0, 6)], status="Closed", subject="Billing", body=angry, mrr=2000)
    pad = spread("P", [(d, 1) for d in range(0, 14, 2)]) + spread("P", [(13, 1)])
    out, _ = run_scoring(tickets(open_rows + shut_rows + pad), classifier, cfg)
    a = out.set_index("account_name")
    assert a.loc["O", "severity_points"] > a.loc["S", "severity_points"] > 0


def test_feature_requests_ignore_the_closed_discount_but_bugs_do_not(classifier, cfg):
    feat = "need permissions feature roadmap audit logs dealbreaker"
    bug = "export timeout error failing broken"
    rows = []
    for acct, status, body in (("FeatOpen", "Open", feat), ("FeatShut", "Resolved", feat),
                               ("BugOpen", "Open", bug), ("BugShut", "Resolved", bug)):
        rows += spread(acct, [(d, 1) for d in range(0, 5)], status=status, subject="x", body=body, mrr=2000)
    rows += spread("Pad", [(d, 1) for d in range(0, 14, 2)])
    out, _ = run_scoring(tickets(rows), classifier, cfg)
    a = out.set_index("account_name")
    assert a.loc["FeatOpen", "severity_points"] == pytest.approx(a.loc["FeatShut", "severity_points"])
    assert a.loc["BugOpen", "severity_points"] > a.loc["BugShut", "severity_points"] > 0
    cfg["scoring"]["status_exempt_categories"] = []
    out2, _ = run_scoring(tickets(rows), classifier, cfg)
    assert out2.set_index("account_name").loc["FeatShut", "severity_points"] < a.loc["FeatShut", "severity_points"]


def test_more_serious_tickets_raise_severity(classifier, cfg):
    angry = "billed twice invoice refund charge"
    one = spread("One", [(1, 1)], subject="Billing", body=angry) + spread("One", [(d, 1) for d in range(2, 8)])
    many = spread("Many", [(d, 1) for d in range(1, 7)], subject="Billing", body=angry)
    out, _ = run_scoring(tickets(one + many + spread("Z", [(0, 1), (13, 1)])), classifier, cfg)
    a = out.set_index("account_name")
    assert a.loc["Many", "severity_points"] > a.loc["One", "severity_points"]
    assert a.loc["Many", "severity_points"] <= 45.0 + 1e-6      # never above the severity weight


def test_polite_burst_is_forced_to_critical(classifier, cfg):
    polite = spread("Polite", [(d, 2) for d in (11, 12, 13)], status="Closed", mrr=9000)
    rest = spread("Quiet", [(d, 1) for d in range(0, 14, 2)], mrr=100)
    out, _ = run_scoring(tickets(polite + rest), classifier, cfg)
    p = out.set_index("account_name").loc["Polite"]
    assert p.tier == "Critical"
    assert p.score >= 75
    assert p.raw_score < 75 and p.override_applied       # the weights alone would not get there
    assert "spike" in p.reason.lower()


def test_tiers_follow_the_cutoffs(cfg):
    assert scoring.tier_for(75, cfg) == "Critical"
    assert scoring.tier_for(74.9, cfg) == "Watch"
    assert scoring.tier_for(45, cfg) == "Watch"
    assert scoring.tier_for(44.9, cfg) == "Healthy"


def test_accounts_without_recent_tickets_are_not_scored(classifier, cfg):
    rows = spread("Recent", [(d, 1) for d in range(30, 45)]) + spread("Gone", [(0, 3)])
    out, meta = run_scoring(tickets(rows), classifier, cfg)
    assert list(out["account_name"]) == ["Recent"]


def test_reason_never_contains_ticket_text(classifier, cfg):
    secret = "zebra-secret-phrase"
    rows = spread("A", [(d, 1) for d in range(0, 14)], subject="Billing", body=f"billed twice invoice refund {secret}")
    out, _ = run_scoring(tickets(rows), classifier, cfg)
    assert secret not in " ".join(out["reason"])


def test_scores_are_between_0_and_100(classifier, cfg):
    rows = spread("A", [(d, 3) for d in range(0, 14)], subject="Billing", body="billed twice invoice refund cancel subscription", mrr=99999)
    rows += spread("B", [(5, 1)], mrr=1)
    out, _ = run_scoring(tickets(rows), classifier, cfg)
    assert out["score"].between(0, 100).all()


# ------------------------------------------------------------------- clustering

def test_identical_texts_share_a_group_and_distance_decides_the_rest():
    m = FakeModel()
    texts = ["csv export timeout error", "csv export timeout error", "csv export timeout failing", "webhook sync records missing"]
    v = m.encode(texts)
    tight = clustering.group_texts(v, texts, 0.05)
    assert tight[0] == tight[1]
    assert len(set(tight)) == 3
    loose = clustering.group_texts(v, texts, 0.6)
    assert loose[0] == loose[1] == loose[2] != loose[3]
    assert len(set(clustering.group_texts(v[:1], texts[:1], 0.3))) == 1


def test_cluster_summary_counts_each_account_once(cfg):
    m = FakeModel()
    texts = ["csv export timeout error"] * 3 + ["csv export timeout failing"] + ["sso audit logs permissions feature"]
    df = tickets([
        ("A", 1, "Open", "Export", texts[0], 1000), ("A", 2, "Open", "Export", texts[1], 1000),
        ("B", 3, "Closed", "Export", texts[2], 2500), ("B", 4, "Open", "Export", texts[3], 2500),
        ("C", 5, "Open", "SSO", texts[4], 4000),
    ])
    df["category"] = ["Repeated_Bug"] * 4 + ["Missing_Feature"]
    ids, clusters = clustering.build_clusters(df, m.encode(texts), texts, texts, cfg)
    big = clusters.iloc[clusters["tickets"].argmax()]
    assert big["tickets"] == 4
    assert big["accounts_affected"] == 2
    assert big["mrr_at_risk"] == 3500.0                  # 1000 + 2500, not 1000*2 + 2500*2
    assert big["open_tickets"] == 3
    assert clusters["cluster_id"].tolist() == ["C01", "C02"]
    assert clusters["mrr_at_risk"].is_monotonic_decreasing
    assert len(ids) == 5 and ids.iloc[0] == ids.iloc[3]


def test_key_phrases_skip_masking_placeholders():
    texts = ["csv export timeout contact [EMAIL] or [PHONE]", "csv export failing timeout [EMAIL]"]
    phrases = clustering.key_phrases(texts, texts + ["how do I add a seat"], 3)
    assert phrases
    assert not any("email" in p or "phone" in p for p in phrases)


# ------------------------------------------------------------------ end to end

def test_analysis_runs_and_writes_outputs(cfg, classifier, tmp_path):
    rows = spread("Angry", [(d, 1) for d in range(0, 14)], status="Open", subject="Billing",
                  body="billed twice invoice refund charge cancel subscription", mrr=5000)
    rows += spread("Calm", [(d, 1) for d in range(0, 14, 2)], mrr=800)
    rows += spread("Bug", [(d, 1) for d in range(0, 8)], subject="Export", body="export timeout error failing broken", mrr=3000)
    result = analyze_mod.analyze(tickets(rows), cfg, model=FakeModel())
    assert set(result.accounts["tier"]) <= {"Critical", "Watch", "Healthy"}
    assert result.accounts.set_index("account_name").loc["Angry", "tier"] in ("Critical", "Watch")
    assert not result.clusters.empty
    assert (result.tickets["cluster_id"] != "").sum() == (
        result.tickets["category"].isin(["Repeated_Bug", "Missing_Feature"]).sum())
    files = analyze_mod.write_outputs(result, tmp_path / "out")
    assert all(p.exists() for p in files.values())
    assert any("history" in n for n in result.notes)
    summary = analyze_mod.format_summary(result, cfg)
    assert "Angry" in summary


def test_empty_history_is_refused(cfg):
    with pytest.raises(ValueError):
        analyze_mod.analyze(pd.DataFrame(columns=["created_at"]), cfg, model=FakeModel())


def _real_model_or_skip(cfg):
    from radar.embeddings import ModelError, load_model

    try:
        return load_model(cfg)
    except ModelError:
        pytest.skip("local embedding model not available")


CLIENT_TIERS = {
    # Critical: billing/cancellation threats and the polite burst. Watch: recurring bugs without
    # a cancellation threat, and the feature-gap accounts. Healthy: Harborview, just under 45.
    "Apex FinTech Partners": "Critical", "Northstar Logistics Corp": "Critical",
    "OmniChannel Brands": "Critical", "Vanguard Retail Group": "Critical",
    "BlueRidge Manufacturing": "Watch", "Solstice E-Commerce": "Watch", "Crestline Media Inc": "Watch",
    "Meridian Health Systems": "Watch", "Kinetic Energy Solutions": "Watch",
    "Harborview Supply Co": "Healthy",
}


@pytest.mark.skipif(not SAMPLE.exists(), reason="client sample file is not in the repository")
def test_client_sample_matches_every_tier_the_client_expects():
    from radar.ingest import ingest_file

    cfg = load_config(ROOT / "config.yaml")
    if not Path(cfg["paths"]["archetypes"]).exists():
        pytest.skip("churn_archetypes.json is not in the repository")
    model = _real_model_or_skip(cfg)
    history = ingest_file(SAMPLE, cfg, store=None).df
    result = analyze_mod.analyze(history, cfg, model=model)
    tiers = result.accounts.set_index("account_name")["tier"].to_dict()
    assert tiers == CLIENT_TIERS
    scores = result.accounts.set_index("account_name")["score"]
    assert scores["Harborview Supply Co"] < 45 <= scores["BlueRidge Manufacturing"]
    assert len(result.clusters) >= 2
    assert result.clusters["tickets"].sum() == result.tickets["cluster_id"].ne("").sum()
