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
    },
    "velocity": {
        "window_days": 14,
        "baseline_days": 90,
        "spike_override_enabled": True,
        "spike_override_ratio": 3.0,
        "spike_override_min_tickets": 5,
        "fallback_recent_days": 5,
        "zero_baseline_floor": 0.5,
    },
    "clustering": {"distance_threshold": None},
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
    for key, value in cfg["paths"].items():
        cfg["paths"][key] = str((base / value).resolve())
    return cfg
