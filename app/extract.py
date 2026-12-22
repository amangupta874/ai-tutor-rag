"""PDF -> clean text pages + embedded diagram extraction (PyMuPDF)."""
import base64
import os
import re
import pymupdf  # pip install pymupdf

# Generic noise: bare page numbers and standard textbook reprint stamps
NOISE = re.compile(r"^(Reprint\s+\d{4}-\d{2}|\d{1,4})$", re.I)
# Final generic caption matcher for ANY textbook/chapter PDF:
#  1. Colon/dash style:        "Fig. 11.9: Reflection of sound" / "Figure 2.1 - Cell"
#  2. Same-line space style:   "Figure 5.1 Cross-section of a leaf" / "Figure 5.3 (a) Open..."
#  3. Split-line style:        "Figure 5.1\nCross-section of a leaf" (number alone on its line)
#  - Rejects mid-sentence prose references ("in Figure 5.1", "shown in Fig. 11.2", "Fig. 11.9. You can...")
FIG_REF_PRECEDERS = re.compile(
    r"\b(in|of|see|from|to|by|as|with|like|at|and|refer|shown|given|below|above|using|between|following)\s*$",
    re.I,
)
FIG_CAPTION_COLON_RE = re.compile(r"(Fig(?:ure)?\.?\s*\d+(?:\.\d+)?\s*[:–—].*)$", re.I)
FIG_CAPTION_SPACE_RE = re.compile(r"(Fig(?:ure)?\.?\s*\d+(?:\.\d+)?\s+(?:[A-Z]|\([a-z0-9]\)).*)$")
FIG_CAPTION_ALONE_RE = re.compile(r"^\s*(Fig(?:ure)?\.?\s*\d+(?:\.\d+)?)\s*$", re.I)


def _match_caption_line(line: str):
    """Return regex match if line starts/contains a genuine figure caption (not a prose reference)."""
    m = FIG_CAPTION_COLON_RE.search(line)
    if m:
        return m
    m = FIG_CAPTION_ALONE_RE.match(line)
    if m:
        return m
    m = FIG_CAPTION_SPACE_RE.search(line)
    if not m:
        return None
    before = line[: m.start()].rstrip()
    if before and FIG_REF_PRECEDERS.search(before):
        return None
    body = m.group(1)
    if re.search(
        r"Fig(?:ure)?\.?\s*\d+(?:\.\d+)?\s+(?:is|are|was|were|shows?|represents?|illustrates?|depicts?|gives?|explains?)\b",
        body,
        re.I,
    ):
        return None
    return m


def _extract_full_captions(page: pymupdf.Page) -> list[tuple[str, pymupdf.Rect]]:
    """Extract complete multi-line figure captions + exact bounding box from PDF text blocks.

    Joins wrapped continuation lines both within the same block AND across immediately
    adjacent blocks directly underneath (common in textbook PDFs like NCERT).
    """
    blocks = [b for b in page.get_text("blocks") if b[6] == 0]
    blocks.sort(key=lambda b: (round(b[1]), b[0]))
    captions: list[tuple[str, pymupdf.Rect]] = []

    for idx, b in enumerate(blocks):
        block_rect = pymupdf.Rect(b[:4])
        lines = [ln.strip() for ln in (b[4] or "").splitlines() if ln.strip()]
        if not lines:
            continue
        i = 0
        while i < len(lines):
            m = _match_caption_line(lines[i])
            if not m:
                i += 1
                continue
            parts = [m.group(1).strip()]
            j = i + 1
            # 1) Continuation lines inside the same block
            while j < len(lines) and len(parts) < 3 and len(" ".join(parts)) < 180:
                nxt = lines[j]
                if parts[-1].endswith((".", "!", "?")):
                    break
                if _match_caption_line(nxt) or re.match(
                    r"^(Activity|\d+\.\d+|Table\b|Q\.|From the |In the |Thus,|Now )", nxt, re.I
                ):
                    break
                parts.append(nxt)
                j += 1

            # 2) If still incomplete (no ending period), check immediately adjacent block below
            if not parts[-1].endswith((".", "!", "?")) and len(parts) < 3:
                cur_bottom = block_rect.y1
                for k in range(idx + 1, min(idx + 4, len(blocks))):
                    nb = blocks[k]
                    n_rect = pymupdf.Rect(nb[:4])
                    # Must sit directly below (small vertical gap) and horizontally aligned
                    if n_rect.y0 - cur_bottom < -2 or n_rect.y0 - cur_bottom > 12:
                        continue
                    if abs(n_rect.x0 - block_rect.x0) > 60:
                        continue
                    n_text = " ".join(ln.strip() for ln in (nb[4] or "").splitlines() if ln.strip())
                    if not n_text or len(n_text) > 100:
                        continue
                    if _match_caption_line(n_text) or re.match(
                        r"^(Activity|\d+\.\d+|Table\b|Q\.|From the |In the |Thus,|Now )", n_text, re.I
                    ):
                        break
                    parts.append(n_text)
                    cur_bottom = n_rect.y1
                    if n_text.endswith((".", "!", "?")) or len(parts) >= 3:
                        break

            full = re.sub(r"\s+", " ", " ".join(parts)).strip()
            # Collapse duplicated caption prefix like "Fig. 11.7: Fig. 11.7:" OR "Figure 5.3 Figure 5.3"
            full = re.sub(r"^(Fig(?:ure)?\.?\s*\d+(?:\.\d+)?\s*[:–—]?\s*)\1+", r"\1", full, flags=re.I)
            # Strip trailing running footer noise like "SOUND 133" or bare page numbers
            full = re.sub(r"\s+[A-Z]{3,}\s+\d{1,4}$", "", full).strip()
            full = re.sub(r"\s+\d{1,4}$", "", full).strip()
            # Skip bare figure labels with no title text attached
            if FIG_CAPTION_ALONE_RE.match(full):
                i += 1
                continue
            captions.append((full, block_rect))
            i += 1
    return captions
WORD_RE = re.compile(r"[a-zA-Z]{4,}")
STOP_WORDS = {"this", "that", "with", "from", "have", "were", "when", "what", "which", "your", "into", "some", "also", "above", "below", "figure", "shows"}


def _dedupe_lines(text: str, repeated_headers: set[str] | None = None) -> str:
    """Collapse consecutive duplicate lines and strip bare numbers / repeated running headers."""
    out = []
    for ln in (line.strip() for line in text.splitlines()):
        if not ln or NOISE.match(ln):
            continue
        if repeated_headers and ln.lower() in repeated_headers:
            continue
        if out and ln == out[-1]:
            continue
        out.append(ln)
    return "\n".join(out)


def _detect_repeated_headers(doc: pymupdf.Document) -> set[str]:
    """Automatically detect short running headers/footers repeated across >=40% of pages (works for any PDF)."""
    if doc.page_count < 3:
        return set()
    line_pages: dict[str, set[int]] = {}
    for idx, page in enumerate(doc):
        for raw in (page.get_text("text") or "").splitlines():
            ln = raw.strip()
            if 2 <= len(ln) <= 60:
                line_pages.setdefault(ln.lower(), set()).add(idx)
    threshold = max(3, int(doc.page_count * 0.4))
    return {ln for ln, pages in line_pages.items() if len(pages) >= threshold}


def extract_pages(pdf_path: str) -> list[dict]:
    """Return list of {'page': int, 'text': str}. Raises ValueError for unreadable/scanned PDFs."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Not a valid PDF: {e}") from e

    if doc.page_count == 0:
        raise ValueError("PDF has no pages")

    repeated_headers = _detect_repeated_headers(doc)
    pages = []
    for i, page in enumerate(doc, start=1):
        mid = page.rect.width / 2
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]

        # Reading order: left column top->bottom, then right column top->bottom
        def key(b):
            col = 0 if b[0] < mid - 20 else 1
            return (col, round(b[1]), b[0])

        blocks.sort(key=key)
        text = "\n".join(b[4] for b in blocks)
        text = _dedupe_lines(text, repeated_headers)
        if text:
            pages.append({"page": i, "text": text})

    total_chars = sum(len(p["text"]) for p in pages)
    if total_chars < 200:
        raise ValueError("No extractable text (scanned PDF?). OCR is not supported.")

    return pages


def _extract_keywords(text: str, limit: int = 8) -> list[str]:
    seen = []
    for w in WORD_RE.findall(text.lower()):
        if w in STOP_WORDS or w in seen:
            continue
        seen.append(w)
        if len(seen) >= limit:
            break
    return seen


def _compute_vector_figure_bbox(
    page: pymupdf.Page,
    cap_rect: pymupdf.Rect,
    text_blocks: list[tuple],
    left_margin: float = 44.0,
    right_margin: float = 44.0,
) -> pymupdf.Rect:
    """Compute a tight, accurate bounding box for a vector/multi-part diagram above its caption.

    Works generically for single-column, two-column, AND full-width figures of any height:
    - Detects full-width captions (or wide vector drawings) automatically.
    - Expands upward over all vector drawings & short diagram labels above the caption.
    - Stops cleanly just below the nearest prose paragraph above the diagram.
    """
    page_rect = page.rect
    mid_x = page_rect.width / 2
    x_min = left_margin
    x_max = page_rect.width - right_margin

    # Determine whether this figure is genuinely full-width (strict threshold prevents
    # single-column captions near the center from grabbing tables/prose in the other column)
    is_full_width = cap_rect.width > page_rect.width * 0.55 and (
        cap_rect.x0 < mid_x - 50 and cap_rect.x1 > mid_x + 50
    )
    cap_cx = (cap_rect.x0 + cap_rect.x1) / 2
    is_left = cap_cx < mid_x

    # Strict column gutter for single-column figures so neighbor tables/text never bleed in,
    # while ALWAYS giving the full column width (never clamping to a narrow caption's width!).
    col_x0 = x_min if (is_full_width or is_left) else mid_x + 2
    col_x1 = x_max if (is_full_width or not is_left) else mid_x - 2

    # Auto-promote to full-width if the PDF is single-column or a wide diagram sits above a short caption:
    # check if there is NO prose block in the opposite column at the same vertical band.
    if not is_full_width:
        has_opp_prose = any(
            (pymupdf.Rect(b[:4]).y1 > max(42.0, cap_rect.y0 - 200) and pymupdf.Rect(b[:4]).y0 < cap_rect.y0 + 10)
            and ((pymupdf.Rect(b[:4]).x0 < mid_x) != is_left)
            and len(re.sub(r"\s+", " ", (b[4] or "")).strip()) >= 45
            for b in text_blocks
        )
        if not has_opp_prose:
            is_full_width = True
            col_x0, col_x1 = x_min, x_max

    # Find vector drawing rects sitting above the caption (within a generous 420pt window)
    draw_rects = []
    for d in page.get_drawings():
        r = d.get("rect")
        if not r:
            continue
        rr = pymupdf.Rect(r) & page_rect
        if rr.is_empty:
            continue
        # Ignore full-page borders or hairline page-margin rules
        if rr.width > page_rect.width * 0.9 or rr.height > page_rect.height * 0.8:
            continue
        if rr.y1 > cap_rect.y0 + 10 or rr.y0 < 28:
            continue
        # Reject drawings from the opposite column when figure is single-column
        if not is_full_width:
            if rr.x1 < col_x0 + 4 or rr.x0 > col_x1 - 4:
                continue
            # Also clip to column boundary so a wide table never leaks horizontally
            rr = rr & pymupdf.Rect(col_x0, 0, col_x1, page_rect.height)
            if rr.is_empty:
                continue
        if cap_rect.y0 - rr.y1 <= 420:
            draw_rects.append(rr)

    # Identify prose paragraphs (multi-word text blocks) that mark the top boundary above the figure
    prose_bottoms = []
    for b in text_blocks:
        br = pymupdf.Rect(b[:4])
        txt = re.sub(r"\s+", " ", (b[4] or "")).strip()
        if br.y1 >= cap_rect.y0 - 40 or br.y0 < 24:
            continue
        if not is_full_width and (br.x1 < col_x0 or br.x0 > col_x1):
            continue
        word_count = len(txt.split())
        # Treat chapter banners/prose blocks as upper ceiling above the figure
        if (len(txt) >= 35 and word_count >= 6) or re.match(r"^(Chapter|C\s*hapter|\d+\s+[A-Z]{3,})", txt):
            prose_bottoms.append(br.y1)

    # Hard upper ceiling: right below the closest prose/header paragraph above the caption
    top_ceiling = max(prose_bottoms) + 6 if prose_bottoms else 42.0
    if cap_rect.y0 - top_ceiling < 90:
        top_ceiling = max(42.0, cap_rect.y0 - 150)

    # Keep only drawings strictly inside [top_ceiling, cap_rect.y0]
    fig_drawings = [r for r in draw_rects if r.y0 >= top_ceiling - 8 and r.y1 <= cap_rect.y0 + 8]

    # Collect short diagram label text blocks strictly inside [top_ceiling, cap_rect.y0] & column
    label_rects = []
    for b in text_blocks:
        br = pymupdf.Rect(b[:4])
        txt = re.sub(r"\s+", " ", (b[4] or "")).strip()
        if not txt or br.y0 < top_ceiling - 4 or br.y1 > cap_rect.y0 + 6:
            continue
        if not is_full_width and (br.x1 < col_x0 or br.x0 > col_x1):
            continue
        if len(txt) < 40:
            label_rects.append(br)

    # Union caption + all drawings + all diagram labels inside the strict figure zone
    all_parts = [cap_rect] + fig_drawings + label_rects
    if fig_drawings:
        union = pymupdf.Rect(all_parts[0])
        for part in all_parts[1:]:
            union |= part
        return pymupdf.Rect(
            max(col_x0, union.x0 - 8),
            max(top_ceiling - 2, union.y0 - 6),
            min(col_x1, union.x1 + 8),
            min(page_rect.height - 20, cap_rect.y1 + 6),
        )

    # Fallback if no vector drawings detected
    return pymupdf.Rect(
        col_x0,
        max(top_ceiling, cap_rect.y0 - 150),
        col_x1,
        min(page_rect.height - 20, cap_rect.y1 + 8),
    )


def _is_usable_diagram(pix: pymupdf.Pixmap) -> bool:
    """Reject solid-black masks, solid-white blanks, and flat low-information images."""
    import numpy as np

    arr = np.frombuffer(pix.samples, dtype=np.uint8)
    if arr.size == 0:
        return False
    mean = float(arr.mean())
    std = float(arr.std())
    return 15.0 < mean < 252.0 and std > 8.0


def extract_images_from_pdf(
    pdf_path: str,
    topic_id: str,
    min_width: int = 90,
    min_height: int = 60,
) -> list[dict]:
    """Extract only genuine figure/diagram crops from a PDF as base64 data URIs.

    No PNG files are written to disk inside the project folder; the website renders
    each diagram directly via <img src="data:image/png;base64,...">.
    """
    doc = pymupdf.open(pdf_path)

    # Pass 1: detect repeated xrefs across pages (watermarks, stamps, logos)
    xref_page_counts: dict[int, set[int]] = {}
    for page_idx, page in enumerate(doc, start=1):
        for info in page.get_image_info(xrefs=True):
            xref = info.get("xref", 0)
            if xref:
                xref_page_counts.setdefault(xref, set()).add(page_idx)

    watermark_threshold = max(3, int(doc.page_count * 0.4))
    watermark_xrefs = {
        xref for xref, pages in xref_page_counts.items() if len(pages) >= watermark_threshold
    }

    results = []
    seen_fig_ids: set[str] = set()  # deduplicate by figure number across whole PDF (e.g. "11.7", "11.8", "11.14")

    for page_idx, page in enumerate(doc, start=1):
        page_rect = page.rect
        page_area = page_rect.width * page_rect.height
        page_text = _dedupe_lines(page.get_text("text") or "")

        # Collect genuine non-watermark embedded image rects on this page
        img_rects = []
        for info in page.get_image_info(xrefs=True):
            xref = info.get("xref", 0)
            if xref in watermark_xrefs:
                continue
            rect = pymupdf.Rect(info["bbox"]) & page_rect
            if rect.is_empty:
                continue
            area = rect.width * rect.height
            if rect.width < min_width or rect.height < min_height:
                continue
            if area > page_area * 0.45:  # skip large background / watermark boxes
                continue
            if any(
                abs(rect.x0 - r.x0) < 8
                and abs(rect.y0 - r.y0) < 8
                and abs(rect.x1 - r.x1) < 8
                and abs(rect.y1 - r.y1) < 8
                for r in img_rects
            ):
                continue
            img_rects.append(rect)

        # Find complete multi-line 'Fig. X.Y: ...' captions directly from PDF text blocks.
        # Group by normalized figure number (e.g. "11.7") and keep the LONGEST caption so
        # truncated/overprinted duplicates like "Fig. 11.8:" are always dropped.
        best_by_fig: dict[str, tuple[str, pymupdf.Rect]] = {}
        for cap_text, cap_rect in _extract_full_captions(page):
            num_match = re.search(r"(\d+(?:\.\d+)?)", cap_text)
            fig_key = num_match.group(1) if num_match else cap_text.lower()[:32]
            if fig_key in seen_fig_ids:
                continue
            prev = best_by_fig.get(fig_key)
            if prev is None or len(cap_text) > len(prev[0]):
                best_by_fig[fig_key] = (cap_text, cap_rect)

        cap_entries = []
        for fig_key, (cap_text, cap_rect) in best_by_fig.items():
            seen_fig_ids.add(fig_key)
            hits = page.search_for(cap_text[:20])
            # Guard against merged footer/neighbor text artificially widening a short caption's block rect
            if hits and (cap_rect.height < 8 or (len(cap_text) < 55 and cap_rect.width > page_rect.width * 0.4)):
                best_rect = hits[0]
            else:
                best_rect = cap_rect
            cap_entries.append((cap_text, best_rect.y0, best_rect))

        # Match each caption to its nearest genuine non-watermark image rect above it
        # using BOTH vertical distance AND horizontal column alignment
        used_rects = set()
        candidates = []
        raw_text_blocks = [b for b in page.get_text("blocks") if b[6] == 0]

        for cap_text, cap_y, cap_rect in cap_entries:
            cap_cx = (cap_rect.x0 + cap_rect.x1) / 2
            best_idx = None
            best_score = 1e9
            for idx, r in enumerate(img_rects):
                if idx in used_rects:
                    continue
                if r.y0 > cap_y + 15:
                    continue
                dy = max(0.0, cap_y - r.y1)
                r_cx = (r.x0 + r.x1) / 2
                dx = abs(r_cx - cap_cx)
                if dx > 140 or dy > 140:
                    continue
                score = dy + dx * 0.8
                if score < best_score:
                    best_score = score
                    best_idx = idx

            if best_idx is not None:
                used_rects.add(best_idx)
                crop = img_rects[best_idx]
            elif cap_rect is not None:
                crop = _compute_vector_figure_bbox(page, cap_rect, raw_text_blocks)
            else:
                continue

            candidates.append((crop, cap_text))

        # Keep any unmatched genuine non-watermark images
        for idx, r in enumerate(img_rects):
            if idx not in used_rects:
                candidates.append((r, f"Diagram from page {page_idx}"))

        for img_num, (crop, title) in enumerate(candidates, start=1):
            padded = (crop + (-2, -2, 2, 2)) & page_rect
            if padded.width < min_width or padded.height < min_height:
                continue
            pix = page.get_pixmap(clip=padded, dpi=180, alpha=False)
            if not _is_usable_diagram(pix):
                continue

            png_bytes = pix.tobytes("png")
            data_url = f"data:image/png;base64,{base64.b64encode(png_bytes).decode('ascii')}"
            fname = f"p{page_idx}_img{img_num}.png"

            description = title if title != f"Diagram from page {page_idx}" else f"Figure from page {page_idx}"
            results.append(
                {
                    "id": f"pdf_img_{len(results) + 1:03d}",
                    "filename": fname,
                    "page": page_idx,
                    "title": title[:140],
                    "keywords": _extract_keywords(title),
                    "description": description,
                    "url": data_url,
                    "source": "pdf",
                    "available": True,
                }
            )

    return results
