"""Thin wrappers over local Ollama. FAKE_MODELS=1 gives a deterministic offline stand-in for tests."""
import hashlib
import re
import httpx
import numpy as np
from . import config as C

DIM = 256


def _fake_embed(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype="float32")
    for w in re.findall(r"[a-z]+", text.lower()):
        if len(w) < 3:
            continue
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    return v


def _apply_embed_prefix(text: str, mode: str) -> str:
    """Apply model-specific retrieval prefixes for asymmetric search."""
    model = C.EMBED_MODEL.lower()
    if "nomic" in model:
        return ("search_query: " if mode == "query" else "search_document: ") + text
    if "mxbai-embed" in model and mode == "query":
        return "Represent this sentence for searching relevant passages: " + text
    return text


def embed(texts: list[str], mode: str = "document") -> np.ndarray:
    """Return L2-normalised float32 matrix (n, d). Normalised => dot product == cosine similarity."""
    if not texts:
        return np.zeros((0, DIM), dtype="float32")

    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
    else:
        prepared = [_apply_embed_prefix(t, mode) for t in texts]
        try:
            r = httpx.post(
                f"{C.OLLAMA_URL}/api/embed",
                json={"model": C.EMBED_MODEL, "input": prepared},
                timeout=120,
            )
            r.raise_for_status()
            m = np.array(r.json()["embeddings"], dtype="float32")
        except httpx.HTTPError as e:
            raise RuntimeError(f"Ollama embedding service unavailable: {e}") from e

    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


def chat(system: str, user: str) -> str:
    """Send a chat completion request to local Ollama."""
    if C.FAKE_MODELS:
        return "[fake-llm] " + user[-200:]

    try:
        r = httpx.post(
            f"{C.OLLAMA_URL}/api/chat",
            timeout=180,
            json={
                "model": C.CHAT_MODEL,
                "stream": False,
                "options": {"temperature": 0.2, "num_ctx": 4096},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
    except httpx.HTTPError as e:
        raise RuntimeError(f"Ollama chat service unavailable: {e}") from e
