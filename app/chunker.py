"""Sentence-aware chunking with overlap. Keeps page + section metadata."""
import re

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEAD = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Za-z].{2,80})$")


def _words(s: str) -> int:
    return len(s.split())


def chunk_pages(pages: list[dict], target_words: int = 140, overlap_words: int = 30) -> list[dict]:
    chunks: list[dict] = []
    section = "Introduction"
    buf: list[str] = []
    buf_pages: set[int] = set()

    def flush(carry_overlap: bool = True):
        nonlocal buf, buf_pages
        if not buf:
            return
        text = " ".join(buf).strip()
        if _words(text) >= 15:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": text,
                    "pages": sorted(buf_pages),
                    "section": section,
                }
            )
        if not carry_overlap or overlap_words <= 0:
            buf, buf_pages = [], set()
            return
        # Overlap: carry tail sentences forward so ideas aren't cut in half
        tail: list[str] = []
        n = 0
        for s in reversed(buf):
            n += _words(s)
            tail.insert(0, s)
            if n >= overlap_words:
                break
        buf = tail
        buf_pages = {max(buf_pages)} if (tail and buf_pages) else set()

    for p in pages:
        lines = p["text"].split("\n")
        para: list[str] = []
        units = []
        for ln in lines:
            if HEAD.match(ln):
                if para:
                    units.append(" ".join(para))
                    para = []
                units.append(("H", ln))
            else:
                para.append(ln)
        if para:
            units.append(" ".join(para))

        for u in units:
            if isinstance(u, tuple):
                flush(carry_overlap=False)
                section = u[1]
                continue
            for s in SENT.split(u):
                s = s.strip()
                if not s:
                    continue
                if _words(s) > target_words:
                    w = s.split()
                    parts = [
                        " ".join(w[i : i + target_words]) for i in range(0, len(w), target_words)
                    ]
                else:
                    parts = [s]
                for part in parts:
                    buf.append(part)
                    buf_pages.add(p["page"])
                    if _words(" ".join(buf)) >= target_words:
                        flush(carry_overlap=True)

    flush(carry_overlap=False)
    return chunks
