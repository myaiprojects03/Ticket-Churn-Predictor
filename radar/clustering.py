"""Group differently worded complaints about the same issue.

Local sentence embeddings + AgglomerativeClustering (cosine distance, average linkage).
Each group is labelled with its top TF-IDF key phrases and its most central ticket.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# placeholders from masking and filler that make poor key phrases
_EXTRA_STOP = {"email", "phone", "card", "redacted", "hi", "hello", "thanks", "thank", "team",
               "support", "please", "just", "need", "like", "get", "got", "us", "ve", "ll",
               "says", "say", "said", "keeps", "may", "can", "cannot", "yesterday", "today"}
_STOP = sorted(set(ENGLISH_STOP_WORDS) | _EXTRA_STOP)


def group_texts(vectors: np.ndarray, texts: list[str], threshold: float) -> np.ndarray:
    """Group id for each text. Identical texts always share a group."""
    unique = list(dict.fromkeys(texts))
    if len(unique) < 2:
        return np.zeros(len(texts), dtype=int)
    first = {t: i for i, t in enumerate(unique)}
    rows = [first[t] for t in texts]
    uvec = np.zeros((len(unique), vectors.shape[1]), dtype=np.float32)
    for i, r in zip(range(len(texts)), rows):
        uvec[r] = vectors[i]
    model = AgglomerativeClustering(
        n_clusters=None, distance_threshold=float(threshold), metric="cosine", linkage="average"
    )
    ulabels = model.fit_predict(uvec)
    return ulabels[rows]


def key_phrases(group_texts_: list[str], corpus: list[str], n: int) -> list[str]:
    """Top TF-IDF phrases (one or two words) for a group, judged against the whole corpus."""
    corpus = [re.sub(r"\[[A-Z]+\]", " ", c) for c in corpus]
    docs = [re.sub(r"\[[A-Z]+\]", " ", g) for g in group_texts_]
    vec = TfidfVectorizer(
        ngram_range=(1, 2), stop_words=_STOP, sublinear_tf=True,
        token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9\-]+\b", lowercase=True,
    )
    try:
        vec.fit(corpus + docs)
        scores = np.asarray(vec.transform(docs).mean(axis=0)).ravel()
    except ValueError:
        return []
    terms = vec.get_feature_names_out()
    # favour phrases over single words: "csv export" reads better than "csv"
    scores = scores * np.array([1.0 + 0.2 * (len(t.split()) - 1) for t in terms])
    chosen: list[str] = []
    used: set[str] = set()
    for i in np.argsort(-scores):
        if scores[i] <= 0 or len(chosen) >= n:
            break
        words = set(terms[i].split())
        if words & used:
            continue
        chosen.append(terms[i])
        used |= words
    return chosen


def _quote(subject: str, body: str, limit: int = 220) -> str:
    # Drop contact-detail sentences ("Contact me at [EMAIL] or [PHONE].") so the quote
    # shows the problem, not the masking placeholders.
    sentences = re.split(r"(?<=[.!?])\s+", str(body or "").strip())
    kept = [x for x in sentences if not re.search(r"\[(EMAIL|PHONE|CARD|REDACTED)\]", x)]
    body = " ".join(kept) if kept else str(body or "")
    text = f"{subject}: {body}".strip(": ").strip()
    text = re.sub(r"\s+", " ", text)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def build_clusters(
    tickets: pd.DataFrame, vectors: np.ndarray, texts: list[str], corpus: list[str], cfg: dict
) -> tuple[pd.Series, pd.DataFrame]:
    """`tickets` holds the tickets to group (already classified), `vectors`/`texts` line up
    with its rows. Returns (cluster id per ticket, one summary row per group)."""
    ccfg = cfg["clustering"]
    empty = pd.DataFrame(columns=[
        "cluster_id", "label", "category", "tickets", "accounts_affected", "mrr_at_risk",
        "open_tickets", "first_seen", "last_seen", "accounts", "sample_quote"])
    if tickets.empty:
        return pd.Series([], dtype=object), empty
    labels = group_texts(vectors, texts, float(ccfg["distance_threshold"]))
    tickets = tickets.reset_index(drop=True)
    rows = []
    for gid in sorted(set(labels)):
        idx = np.where(labels == gid)[0]
        grp = tickets.iloc[idx]
        centroid = vectors[idx].mean(axis=0)
        central = idx[int(np.argmax(vectors[idx] @ centroid))]
        phrases = key_phrases([texts[i] for i in idx], corpus, int(ccfg["top_phrases"]))
        accounts = grp["account_name"].unique()
        mrr = grp.sort_values("created_at").groupby("account_name")["mrr_value"].last()
        rows.append(
            {
                "_gid": gid,
                "label": ", ".join(phrases) if phrases else "(no clear phrase)",
                "category": grp["category"].value_counts().index[0],
                "tickets": len(grp),
                "accounts_affected": len(accounts),
                "mrr_at_risk": float(mrr.sum()),            # each affected account counted once
                "open_tickets": int(grp["status"].str.lower().isin(["open", "pending"]).sum()),
                "first_seen": grp["created_at"].min(),
                "last_seen": grp["created_at"].max(),
                "accounts": "; ".join(sorted(accounts)),
                "sample_quote": _quote(tickets.at[central, "subject"], tickets.at[central, "body"]),
            }
        )
    out = pd.DataFrame(rows).sort_values(["mrr_at_risk", "tickets"], ascending=False).reset_index(drop=True)
    out.insert(0, "cluster_id", [f"C{i + 1:02d}" for i in range(len(out))])
    ids = dict(zip(out["_gid"], out["cluster_id"]))
    out = out.drop(columns="_gid")
    per_ticket = pd.Series([ids[g] for g in labels], index=tickets.index, name="cluster_id")
    return per_ticket, out
