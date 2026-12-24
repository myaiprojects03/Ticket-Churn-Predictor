"""Ticket-volume velocity and the spike override.

Normal comparison: tickets per day in the recent window (14 days) against tickets per
day in the baseline (up to 90 days of earlier history).

Thin-history fallback (the sample file and the first live weeks): when fewer than
`min_baseline_days` of history sit before the recent window, compare the last
`fallback_recent_days` days with the earlier days that are in the data.

Every ticket counts here whatever its status.
"""
from __future__ import annotations

import pandas as pd


def window_bounds(tickets: pd.DataFrame, cfg: dict, as_of: str | pd.Timestamp | None = None) -> dict:
    """Recent window and history start. `as_of` defaults to the newest ticket's day."""
    v = cfg["velocity"]
    last = pd.Timestamp(as_of) if as_of is not None else tickets["created_at"].max()
    end = last.normalize() + pd.Timedelta(days=1)             # exclusive end of the last day
    start = end - pd.Timedelta(days=int(v["window_days"]))
    first = tickets["created_at"].min().normalize()
    return {"start": start, "end": end, "history_start": first,
            "days_before_window": max(0, (start - first).days)}


def compute(tickets: pd.DataFrame, cfg: dict, as_of=None) -> tuple[pd.DataFrame, dict]:
    """One row per account that has tickets in the recent window."""
    v = cfg["velocity"]
    b = window_bounds(tickets, cfg, as_of)
    window_days = int(v["window_days"])
    min_t = int(v["spike_override_min_tickets"])
    ratio_cap = float(v["spike_override_ratio"])
    fallback = b["days_before_window"] < int(v["min_baseline_days"])
    meta = {**b, "mode": "fallback" if fallback else "standard"}

    t = tickets[tickets["created_at"] < b["end"]]
    in_window = t[t["created_at"] >= b["start"]]
    rows = []
    for account, win in in_window.groupby("account_name", sort=True):
        n_win = len(win)
        mine = t[t["account_name"] == account]["created_at"]
        if fallback:
            recent_days = int(v["fallback_recent_days"])
            recent_start = b["end"] - pd.Timedelta(days=recent_days)
            prior_days = max(0, (recent_start - b["history_start"]).days)
            n_recent = int((mine >= recent_start).sum())
            n_prior = int(((mine < recent_start) & (mine >= b["history_start"])).sum())
            recent_rate = n_recent / recent_days
            if prior_days == 0:
                base_rate = float(v["zero_baseline_floor"])
            else:
                base_rate = max(n_prior / prior_days, float(v["zero_baseline_floor"]))
            compare = f"last {recent_days} days vs {prior_days} earlier days"
        else:
            used = min(int(v["baseline_days"]), b["days_before_window"])
            base_start = b["start"] - pd.Timedelta(days=used)
            n_prior = int(((mine < b["start"]) & (mine >= base_start)).sum())
            n_recent = n_win
            recent_rate = n_win / window_days
            base_rate = max(n_prior, float(v["baseline_floor_tickets"])) / used
            compare = f"last {window_days} days vs {used} earlier days"
        ratio = recent_rate / base_rate
        no_history = n_prior == 0
        volume_ok = n_win >= min_t
        spike = bool(v["spike_override_enabled"]) and volume_ok and (no_history or ratio >= ratio_cap)
        if no_history and volume_ok:
            score = 1.0
        else:
            score = min(1.0, max(0.0, (ratio - 1.0) / (ratio_cap - 1.0)))
        score *= min(1.0, n_win / min_t)                       # tiny accounts barely register
        rows.append(
            {
                "account_name": account,
                "tickets_14d": n_win,
                "recent_tickets": n_recent,
                "prior_tickets": n_prior,
                "velocity_ratio": round(ratio, 2),
                "no_prior_history": no_history,
                "spike": spike,
                "velocity_score": round(score, 4),
                "velocity_compare": compare,
            }
        )
    return pd.DataFrame(rows), meta
