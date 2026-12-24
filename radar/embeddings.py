"""Local sentence embeddings.

The model is read from disk. Network access and usage reporting are switched off
before the libraries are loaded, so ticket text can never leave the machine.
"""
from __future__ import annotations

import os

# Must be set before sentence_transformers / huggingface_hub are imported.
for _key, _val in (
    ("HF_HUB_OFFLINE", "1"),
    ("TRANSFORMERS_OFFLINE", "1"),
    ("HF_HUB_DISABLE_TELEMETRY", "1"),
    ("ANONYMIZED_TELEMETRY", "False"),
    ("TOKENIZERS_PARALLELISM", "false"),
):
    os.environ.setdefault(_key, _val)

import numpy as np  # noqa: E402

_MODELS: dict[str, object] = {}


class ModelError(RuntimeError):
    """The embedding model could not be loaded from disk."""


def load_model(cfg: dict):
    """Load (once) the sentence-embedding model named in config.yaml."""
    name = cfg["models"].get("local_dir") or cfg["models"]["embedding"]
    if name in _MODELS:
        return _MODELS[name]
    import warnings

    from sentence_transformers import SentenceTransformer

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SentenceTransformer(str(name), device="cpu")
    except Exception as exc:  # noqa: BLE001 - library raises many types
        raise ModelError(
            f"Could not load the embedding model '{name}' from disk ({exc}). "
            "The tool never downloads models while it runs; place the model files in "
            "models.local_dir (see config.yaml)."
        ) from None
    _MODELS[name] = model
    return model


def embed(model, texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Unit-length embeddings, one row per text. Identical texts are encoded once."""
    texts = [t if isinstance(t, str) else "" for t in texts]
    if not texts:
        return np.zeros((0, model.get_sentence_embedding_dimension()), dtype=np.float32)
    unique = list(dict.fromkeys(texts))
    vecs = model.encode(
        unique, batch_size=batch_size, normalize_embeddings=True,
        show_progress_bar=False, convert_to_numpy=True,
    )
    index = {t: i for i, t in enumerate(unique)}
    return vecs[[index[t] for t in texts]].astype(np.float32)
