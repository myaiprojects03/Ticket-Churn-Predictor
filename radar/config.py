"""Load and validate config.yaml."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "paths": {
        "column_mapping": "column_mapping.json",
        "archetypes": "churn_archetypes.json",
        "history_db": "data/history.db",
        "output_dir": "output",
    },
    "ingest": {"dayfirst": False, "min_mrr": 0},
    "masking": {
        "custom_redactions": [],
        "placeholders": {
            "email": "[EMAIL]",
            "phone": "[PHONE]",
            "card": "[CARD]",
            "custom": "[REDACTED]",
        },
    },
    "scoring": {
        "weights": {"severity": 0.45, "velocity": 0.35, "mrr": 0.20},
        "tiers": {"critical_min": 75, "watch_min": 45},
        "status_weights": {"open": 1.0, "pending": 1.0, "closed": 0.5, "resolved": 0.5},
        "status_exempt_categories": ["Missing_Feature"],
        "severity": {
            "escalation_bonus_per_hit": 0.10,
            "escalation_bonus_cap": 0.30,
            "ticket_impact": 0.40,
        },
    },
    "velocity": {
        "window_days": 14,
        "baseline_days": 90,
        "spike_override_enabled": True,
        "spike_override_ratio": 3.0,
        "spike_override_min_tickets": 5,
        "min_baseline_days": 14,
        "fallback_recent_days": 5,
        "zero_baseline_floor": 0.5,
        "baseline_floor_tickets": 1,
    },
    "classifier": {"keyword_boost": 0.08, "min_similarity": 0.60},
    "models": {"embedding": "sentence-transformers/all-MiniLM-L6-v2", "local_dir": None},
    "clustering": {
        "categories": ["Repeated_Bug", "Missing_Feature"],
        "distance_threshold": 0.60,
        "min_group_tickets": 1,
        "top_phrases": 3,
    },
}


class ConfigError(ValueError):
    """config.yaml has a value the tool cannot use."""


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def validate(cfg: dict) -> None:
    w = cfg["scoring"]["weights"]
    total = sum(float(v) for v in w.values())
    if abs(total - 1.0) > 0.001:
        raise ConfigError(f"scoring.weights must add up to 1.0 (they add up to {total:.2f}).")
    t = cfg["scoring"]["tiers"]
    if not 0 <= float(t["watch_min"]) < float(t["critical_min"]) <= 100:
        raise ConfigError("scoring.tiers needs 0 <= watch_min < critical_min <= 100.")
    v = cfg["velocity"]
    if float(v["spike_override_ratio"]) <= 1:
        raise ConfigError("velocity.spike_override_ratio must be greater than 1.")
    for key in ("window_days", "baseline_days", "fallback_recent_days", "spike_override_min_tickets"):
        if int(v[key]) < 1:
            raise ConfigError(f"velocity.{key} must be at least 1.")
    sw = cfg["scoring"]["status_weights"]
    if not all(0 <= float(x) <= 1 for x in sw.values()):
        raise ConfigError("scoring.status_weights must be between 0 and 1.")
    exempt = cfg["scoring"]["status_exempt_categories"]
    if not isinstance(exempt, list) or not all(isinstance(x, str) for x in exempt):
        raise ConfigError("scoring.status_exempt_categories must be a list of category names.")
    sev = cfg["scoring"]["severity"]
    if not 0 < float(sev["ticket_impact"]) <= 1:
        raise ConfigError("scoring.severity.ticket_impact must be above 0 and at most 1.")
    thr = cfg["clustering"]["distance_threshold"]
    if thr is not None and not 0 < float(thr) < 2:
        raise ConfigError("clustering.distance_threshold must be between 0 and 2 (cosine distance).")
    terms = cfg["masking"]["custom_redactions"]
    if not isinstance(terms, list) or not all(isinstance(x, str) for x in terms):
        raise ConfigError("masking.custom_redactions must be a list of text values.")


def load_config(path: str | Path) -> dict:
    """Read config.yaml, fill in defaults, resolve paths against the file's folder."""
    path = Path(path).resolve()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"config.yaml is not valid YAML: {exc}") from None
    cfg = _merge(DEFAULTS, raw)
    validate(cfg)
    base = path.parent
    cfg["_base_dir"] = base
    local = cfg["models"].get("local_dir")
    if local:
        cfg["models"]["local_dir"] = str((base / local).resolve())
    for key, value in cfg["paths"].items():
        cfg["paths"][key] = str((base / value).resolve())
    return cfg
