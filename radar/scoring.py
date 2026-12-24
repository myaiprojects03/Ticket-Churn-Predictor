"""Account_Churn_Risk_Score (0 to 100) and risk tier for every account."""
from __future__ import annotations

import pandas as pd

from . import velocity as vel

TIERS = ("Critical", "Watch", "Healthy")


def status_weight(status: object, cfg: dict) -> float:
    weights = cfg["scoring"]["status_weights"]
    return float(weights.get(str(status).strip().lower(), 1.0))


def tier_for(score: float, cfg: dict) -> str:
    t = cfg["scoring"]["tiers"]
    if score >= float(t["critical_min"]):
        return "Critical"
    if score >= float(t["watch_min"]):
        return "Watch"
    return "Healthy"


def _excess(tickets: pd.DataFrame, cfg: dict, general_base: float) -> pd.Series:
    """Each ticket's risk above the routine level, after the status weighting (0 to 1)."""
    exempt = set(cfg["scoring"]["status_exempt_categories"])
    weight = [
        1.0 if cat in exempt else status_weight(st, cfg)
        for cat, st in zip(tickets["category"], tickets["status"])
    ]
    adj = tickets["severity"] * pd.Series(weight, index=tickets.index)
    return ((adj - general_base).clip(lower=0) / (1.0 - general_base)).clip(upper=1.0)


def _severity(excess: pd.Series, cfg: dict) -> float:
    """Combine the tickets' risk so that more serious tickets count for more (0 to 1)."""
    impact = float(cfg["scoring"]["severity"]["ticket_impact"])
    remaining = 1.0
    for e in excess:
        remaining *= 1.0 - impact * float(e)
    return 1.0 - remaining


def _reason(row: dict, win: pd.DataFrame, excess: pd.Series, pts: dict, cfg: dict) -> str:
    """One plain sentence on why the account scored as it did. Never quotes ticket text."""
    parts: list[str] = []
    if row["spike"]:
        if row["no_prior_history"]:
            parts.append(f"Ticket spike: {row['tickets_14d']} tickets in {cfg['velocity']['window_days']} days and no tickets before that")
        else:
            parts.append(f"Ticket spike: {row['velocity_ratio']:.1f}x normal volume ({row['tickets_14d']} tickets in {cfg['velocity']['window_days']} days)")
    risky = win[(win["category"] != "Low_Risk_General") & (excess.reindex(win.index) > 0)]
    if len(risky):
        carried = excess.reindex(risky.index).groupby(risky["category"]).sum().sort_values(ascending=False)
        mains = list(carried.index[:2])
        counts = [f"{int((risky['category'] == m).sum())} {m.replace('_', ' ').lower()}" for m in mains]
        text = f"{' and '.join(counts)} of {len(win)} tickets"
        in_main = risky[risky["category"].isin(mains)]
        phrases = [p for ph in in_main["escalation_phrases"] for p in ph.split("; ") if p]
        if phrases:
            common = pd.Series(phrases).value_counts().index[:2]
            text += f" (escalation: {', '.join(common)})"
        parts.append(text)
    elif not parts:
        parts.append("Mostly routine, low-risk tickets")
    elif row["spike"]:
        parts.append("tickets are routine and polite")
    if not row["spike"] and pts["velocity"] >= 0.5 * pts["severity"] and pts["velocity"] > 5:
        parts.append(f"volume is up {row['velocity_ratio']:.1f}x")
    return "; ".join(parts)


def score_accounts(history: pd.DataFrame, window: pd.DataFrame, cfg: dict, general_base: float, as_of=None) -> tuple[pd.DataFrame, dict]:
    """`history` is every stored ticket (for the volume comparison). `window` is the
    recent-window tickets with their category/severity columns. `general_base` is
    the severity of a routine ticket (the Low_Risk_General weight on the 0-1 scale).
    Returns one row per account with tickets in the recent window."""
    velocity, meta = vel.compute(history, cfg, as_of)
    if velocity.empty:
        return velocity, meta
    win_all = window
    mrr = (win_all.sort_values("created_at").groupby("account_name")["mrr_value"].last())
    w = cfg["scoring"]["weights"]
    crit = float(cfg["scoring"]["tiers"]["critical_min"])
    out = []
    mrr_rank = mrr.rank(pct=True, method="average")

    for rec in velocity.to_dict("records"):
        acct = rec["account_name"]
        win = win_all[win_all["account_name"] == acct]
        excess = _excess(win, cfg, general_base)
        sev = _severity(excess, cfg)
        pts = {
            "severity": 100 * w["severity"] * sev,
            "velocity": 100 * w["velocity"] * rec["velocity_score"],
            "mrr": 100 * w["mrr"] * float(mrr_rank[acct]),
        }
        raw = sum(pts.values())
        override = bool(rec["spike"] and raw < crit)
        score = max(raw, crit) if rec["spike"] else raw
        open_n = int(win["status"].str.lower().isin(["open", "pending"]).sum())
        out.append(
            {
                "account_name": acct,
                "tier": "Critical" if rec["spike"] else tier_for(score, cfg),
                "score": round(score, 1),
                "raw_score": round(raw, 1),
                "override_applied": override,
                "mrr": float(mrr[acct]),
                "tickets_14d": rec["tickets_14d"],
                "open_tickets": open_n,
                "velocity_ratio": rec["velocity_ratio"],
                "spike": rec["spike"],
                "no_prior_history": rec["no_prior_history"],
                "severity_points": round(pts["severity"], 1),
                "velocity_points": round(pts["velocity"], 1),
                "mrr_points": round(pts["mrr"], 1),
                "top_category": (win["category"].value_counts().index[0]),
                "reason": _reason(rec, win, excess, pts, cfg),
            }
        )
    res = pd.DataFrame(out).sort_values(["score", "mrr"], ascending=False).reset_index(drop=True)
    return res, meta
