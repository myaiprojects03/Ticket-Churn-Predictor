"""Ticket classification and per-ticket severity.

Two layers, as agreed with the client:
  1. escalation phrases from churn_archetypes.json (exact phrase matches), and
  2. a local classifier: similarity between the ticket and each category's prototype
     phrases, measured with sentence embeddings.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .embeddings import embed

GENERAL = "Low_Risk_General"


class ArchetypeError(ValueError):
    """churn_archetypes.json is missing something the tool needs."""


@dataclass
class Archetype:
    category: str
    weight: float
    keywords: list[str]
    prototypes: list[str]
    patterns: list[tuple[str, re.Pattern]]


def _phrase_pattern(phrase: str) -> re.Pattern:
    # Whole-phrase match, case-insensitive. The last word may carry a suffix so that
    # "crash" also finds "crashes" and "refund" finds "refunded".
    parts = [re.escape(p) for p in phrase.strip().split()]
    return re.compile(r"(?<!\w)" + r"\s+".join(parts) + r"\w*", re.IGNORECASE)


def load_archetypes(path: str | Path) -> list[Archetype]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ArchetypeError(f"archetypes file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise ArchetypeError(f"archetypes file is not valid JSON: {exc}") from None
    out: list[Archetype] = []
    for item in raw.get("archetypes", []):
        try:
            kws = [k for k in item.get("escalation_keywords", []) if str(k).strip()]
            out.append(
                Archetype(
                    category=item["category"],
                    weight=float(item["weight"]),
                    keywords=kws,
                    prototypes=list(item["prototype_phrases"]),
                    patterns=[(k, _phrase_pattern(k)) for k in kws],
                )
            )
        except KeyError as exc:
            raise ArchetypeError(f"an archetype is missing the field {exc}") from None
    if not out:
        raise ArchetypeError("archetypes file has no archetypes")
    if not any(a.category == GENERAL for a in out):
        raise ArchetypeError(f"archetypes file needs a '{GENERAL}' category")
    return out


def ticket_text(df: pd.DataFrame) -> list[str]:
    """Subject plus message, the text every later step reads (already masked)."""
    subj = df["subject"].fillna("").astype(str)
    body = df["body"].fillna("").astype(str)
    return [f"{s}. {b}".strip(". ").strip() for s, b in zip(subj, body)]


class Classifier:
    def __init__(self, archetypes: list[Archetype], model, cfg: dict) -> None:
        self.archetypes = archetypes
        self.model = model
        self.keyword_boost = float(cfg["classifier"]["keyword_boost"])
        self.min_similarity = float(cfg["classifier"]["min_similarity"])
        sev = cfg["scoring"]["severity"]
        self.bonus_per_hit = float(sev["escalation_bonus_per_hit"])
        self.bonus_cap = float(sev["escalation_bonus_cap"])
        self.max_weight = max(a.weight for a in archetypes)
        self.general_base = next(a.weight for a in archetypes if a.category == GENERAL) / self.max_weight
        # one embedding row per prototype phrase, remembering which category owns it
        protos, owner = [], []
        for i, a in enumerate(archetypes):
            for p in a.prototypes:
                protos.append(p)
                owner.append(i)
        self._proto_vecs = embed(model, protos)
        self._owner = np.array(owner)

    def classify(self, texts: list[str], vectors: np.ndarray | None = None) -> pd.DataFrame:
        """One row per text: category, similarity, escalation phrases and severity (0 to 1)."""
        vecs = embed(self.model, texts) if vectors is None else vectors
        sims = vecs @ self._proto_vecs.T                      # tickets x prototypes
        cat_sim = np.column_stack(
            [sims[:, self._owner == i].max(axis=1) for i in range(len(self.archetypes))]
        )
        rows = []
        gen_idx = next(i for i, a in enumerate(self.archetypes) if a.category == GENERAL)
        for n, text in enumerate(texts):
            found: list[str] = []
            per_cat = np.zeros(len(self.archetypes))
            for i, a in enumerate(self.archetypes):
                for kw, pat in a.patterns:
                    if pat.search(text or ""):
                        per_cat[i] += 1
                        if kw not in found:
                            found.append(kw)
            score = cat_sim[n] + self.keyword_boost * per_cat
            best = int(np.argmax(score))
            # A risk category must be a genuinely close match, otherwise the ticket is
            # treated as general. This keeps polite everyday questions from being
            # scored as billing disputes or bugs on a weak resemblance.
            if best != gen_idx and score[best] < self.min_similarity:
                best = gen_idx
            a = self.archetypes[best]
            base = a.weight / self.max_weight
            bonus = min(self.bonus_cap, self.bonus_per_hit * len(found))
            rows.append(
                {
                    "category": a.category,
                    "category_similarity": round(float(cat_sim[n, best]), 4),
                    "escalation_phrases": "; ".join(found),
                    "escalation_hits": len(found),
                    "severity": round(min(1.0, base + bonus), 4),
                }
            )
        return pd.DataFrame(rows)
