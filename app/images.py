"""Image metadata loading, embedding index, and strict single-image selection."""
import json
import os
import re
import numpy as np
from . import config as C, llm

# Generic chapter words that match too many unrelated questions
GENERIC_WORDS = {
    "sound", "sounds", "wave", "waves", "chapter", "diagram", "page",
    "high", "low", "object", "objects", "travel", "travels", "produce",
    "produces", "produced", "producing", "used", "using", "shows", "show",
    "form", "medium", "called", "like", "back", "into", "from", "with",
}


def load_images(path: str = "data/images.json") -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    out = []
    for it in items:
        available = os.path.exists(os.path.join(C.STATIC_IMAGES_DIR, it["filename"]))
        out.append({**it, "available": available})
    return out


def image_text(it: dict) -> str:
    """Text embedded for each diagram: title + keywords + description."""
    return f"{it['title']}. {', '.join(it['keywords'])}. {it['description']}"


def build_image_index(items: list[dict]) -> np.ndarray:
    if not items:
        return np.zeros((0, llm.DIM), dtype="float32")
    return llm.embed([image_text(i) for i in items], mode="document")


def _specific_tokens(text: str) -> set[str]:
    """Return lowercase words >= 4 chars excluding generic chapter stopwords."""
    return {
        w for w in re.findall(r"[a-z]{4,}", (text or "").lower())
        if w not in GENERIC_WORDS
    }


def _distinctive_keyword_hits(query: str, item: dict) -> int:
    q_tokens = _specific_tokens(query)
    if not q_tokens:
        return 0
    item_text = f"{item.get('title', '')} {' '.join(item.get('keywords', []))}"
    i_tokens = _specific_tokens(item_text)
    # Match exact token or simple shared stem (e.g. "vibrat" matching "vibrating"/"vibration")
    hits = 0
    for qt in q_tokens:
        stem = qt[:5]
        if qt in i_tokens or any(it.startswith(stem) for it in i_tokens):
            hits += 1
    return hits


def pick_image(
    query: str,
    answer_text: str,
    items: list[dict],
    img_vecs: np.ndarray,
    grounded: bool = True,
    source_pages: set[int] | None = None,
):
    """Return ONE genuinely relevant diagram or None.

    Strict precision rules (a wrong diagram is worse than no diagram):
    1. Return None on refusals (grounded=False).
    2. Require at least IMG_MIN_KEYWORD_HITS distinctive word overlap between the
       student's QUESTION and the figure's caption/keywords (unless sim >= 0.78).
    3. For PDF-extracted figures, prefer figures on or adjacent (+-1 page) to the
       retrieved source pages so an answer from p.8 never grabs a figure from p.4.
    4. Require final score >= IMG_MIN_SIM.
    """
    if not grounded or not items or len(img_vecs) == 0:
        return None

    qv = llm.embed([query, answer_text[:500]], mode="query")
    raw_q = img_vecs @ qv[0]
    raw_a = img_vecs @ qv[1]
    scores = 0.7 * raw_q + 0.3 * raw_a

    best_idx = None
    best_score = -1.0

    for j, it in enumerate(items):
        # Page alignment guard for PDF-extracted images
        img_page = it.get("page")
        if source_pages and img_page is not None:
            if not any(abs(img_page - sp) <= 1 for sp in source_pages):
                continue

        kw_hits = _distinctive_keyword_hits(query, it)
        sc = float(scores[j]) + 0.02 * min(kw_hits, 3)

        # Require real distinctive keyword overlap unless embedding match is very strong
        if kw_hits < C.IMG_MIN_KEYWORD_HITS and float(raw_q[j]) < 0.78:
            continue

        if sc >= C.IMG_MIN_SIM and sc > best_score:
            best_score = sc
            best_idx = j

    if best_idx is None:
        return None

    return {
        **items[best_idx],
        "url": items[best_idx].get("url") or f"/static/images/{items[best_idx]['filename']}",
        "score": round(float(best_score), 3),
    }
