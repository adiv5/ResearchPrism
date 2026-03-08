"""
utils/figure_extractor.py
─────────────────────────
Adapter of the extract_diagrams.py engine for in-process use.

Instead of writing PNG files to disk, returns a list of dicts:
    {
        "label":   "Fig 1",          # human display name
        "caption": "Fig1: …",        # full caption text (may be empty)
        "data":    <bytes>,          # PNG bytes
        "width":   <int>,            # pixel width
        "height":  <int>,            # pixel height
        "page":    <int>,            # 1-based page number
    }

All layout decisions are fully data-driven (no hardcoded pixel values).
Requires: pdfplumber, pdf2image, pillow, numpy
"""

from __future__ import annotations
import io, re
import numpy as np

# ── Regex constants (mirrors extract_diagrams.py) ────────────────────────────
_FIG_WORD_RE  = re.compile(r'^(?:fig(?:ure)?\.?|figure)$', re.IGNORECASE)
_FIG_MERGE_RE = re.compile(r'^(?:fig(?:ure)?\.?\s*|figure\s*)(\d+)', re.IGNORECASE)
_NUM_RE       = re.compile(r'^(\d+)[.\:\-]?$')

DPI = 250   # render resolution — same default as standalone script


# ─── Document-level statistics ───────────────────────────────────────────────

def _compute_doc_stats(plumb_pdf) -> dict:
    word_heights, word_widths = [], []
    for page in plumb_pdf.pages:
        for w in (page.extract_words() or []):
            h  = w["bottom"] - w["top"]
            ww = w["x1"] - w["x0"]
            if h  > 1: word_heights.append(h)
            if ww > 1: word_widths.append(ww)
    word_h = float(np.median(word_heights)) if word_heights else 10.0
    word_w = float(np.median(word_widths))  if word_widths  else 20.0
    return {
        "word_h":   word_h,
        "word_w":   word_w,
        "sig_gap":  word_h * 0.5,
        "line_tol": word_h * 0.4,
    }


# ─── Line grouping ───────────────────────────────────────────────────────────

def _lines_from_words(words: list, line_tol: float) -> list[dict]:
    if not words:
        return []
    ws = sorted(words, key=lambda w: w["top"])
    lines, cur = [], [ws[0]]
    for w in ws[1:]:
        if abs(w["top"] - cur[0]["top"]) < line_tol:
            cur.append(w)
        else:
            lines.append(cur); cur = [w]
    lines.append(cur)
    return [{"top":    min(w["top"]    for w in ln),
             "bottom": max(w["bottom"] for w in ln),
             "x0":     min(w["x0"]     for w in ln),
             "x1":     max(w["x1"]     for w in ln),
             "words":  ln} for ln in lines]


# ─── Caption detection ───────────────────────────────────────────────────────

def _find_captions(words: list, page_w: float, doc_stats: dict) -> list[dict]:
    captions        = []
    cap_height_limit = doc_stats["word_h"] * 8
    i = 0
    while i < len(words):
        w, token = words[i], words[i]["text"]
        fig_num  = None

        m = _FIG_MERGE_RE.match(token)
        if m:
            fig_num = m.group(1)
        elif _FIG_WORD_RE.match(token) and i + 1 < len(words):
            nxt = words[i + 1]
            if (abs(nxt["top"] - w["top"]) < doc_stats["line_tol"]
                    and re.match(r'^\d', nxt["text"])):
                if i > 0:
                    prev = words[i - 1]
                    if (abs(prev["top"] - w["top"]) < doc_stats["line_tol"]
                            and not re.search(r'[.!?]\s*$', prev["text"])):
                        i += 1; continue
                nm = _NUM_RE.match(nxt["text"])
                fig_num = (nm.group(1) if nm
                           else re.match(r'\d+', nxt["text"]).group())

        if fig_num is None:
            i += 1; continue

        # ── Collect full caption text ─────────────────────────────────────
        label  = f"Fig {fig_num}"
        y_top  = w["top"]; y_bot = w["bottom"]
        x0, x1 = w["x0"], w["x1"]
        cap_words = [w]

        j = i + 1
        while j < len(words):
            nw = words[j]
            if _FIG_MERGE_RE.match(nw["text"]) or _FIG_WORD_RE.match(nw["text"]):
                break
            if nw["top"] > y_top + cap_height_limit:
                break
            if abs((nw["x0"] + nw["x1"]) / 2 - (x0 + x1) / 2) > page_w * 0.45:
                break
            cap_words.append(nw)
            y_bot = max(y_bot, nw["bottom"])
            x0 = min(x0, nw["x0"]); x1 = max(x1, nw["x1"])
            j += 1

        caption_text = " ".join(cw["text"] for cw in cap_words)
        captions.append({"label": label, "fig_num": int(fig_num),
                         "y_top": y_top, "y_bottom": y_bot,
                         "x0": x0, "x1": x1,
                         "caption_text": caption_text})
        i = j

    captions.sort(key=lambda c: c["y_top"])
    seen, deduped = set(), []
    for c in captions:
        if c["label"] not in seen:
            seen.add(c["label"]); deduped.append(c)
    return deduped


# ─── Header / footer detection ───────────────────────────────────────────────

def _detect_header_footer(words: list, page_h: float,
                          doc_stats: dict) -> tuple[float, float]:
    sig_gap   = doc_stats["sig_gap"]
    line_tol  = doc_stats["line_tol"]
    all_lines = _lines_from_words(words, line_tol)
    if not all_lines:
        return 0.0, page_h

    total_lines       = len(all_lines)
    small_cluster_max = max(2, int(total_lines * 0.20))

    header_bottom = 0.0
    top_half = [ln for ln in all_lines if ln["top"] < page_h * 0.50]
    for k in range(len(top_half) - 1):
        gap = top_half[k + 1]["top"] - top_half[k]["bottom"]
        if gap >= sig_gap:
            cluster_above = top_half[:k + 1]
            if len(cluster_above) <= small_cluster_max:
                if k + 2 < len(top_half):
                    next_gap      = top_half[k + 2]["top"] - top_half[k + 1]["bottom"]
                    cluster_through = top_half[:k + 2]
                    if (next_gap >= sig_gap
                            and len(cluster_through) <= small_cluster_max * 2):
                        header_bottom = top_half[k + 1]["bottom"] + 2
                        break
                header_bottom = top_half[k]["bottom"] + 2
                break

    footer_top = page_h
    bot_half = [ln for ln in all_lines if ln["bottom"] > page_h * 0.50]
    for k in range(len(bot_half) - 1, 0, -1):
        gap           = bot_half[k]["top"] - bot_half[k - 1]["bottom"]
        cluster_below = bot_half[k:]
        if gap >= sig_gap and len(cluster_below) <= small_cluster_max:
            footer_top = bot_half[k]["top"] - 2
            break

    return header_bottom, footer_top


# ─── Column detection ────────────────────────────────────────────────────────

def _detect_columns(words: list, page_w: float,
                    header_bottom: float, footer_top: float,
                    doc_stats: dict) -> list[tuple]:
    body = [w for w in words
            if w["top"] > header_bottom and w["bottom"] < footer_top
            and not (_FIG_MERGE_RE.match(w["text"]) or _FIG_WORD_RE.match(w["text"]))]
    if not body:
        return [(0.0, page_w)]

    xmids = np.array([(w["x0"] + w["x1"]) / 2 for w in body])
    lo, hi = xmids.min(), xmids.max()
    if hi - lo < 10:
        return [(float(lo), float(hi))]

    text_span = hi - lo
    bin_w     = max(text_span * 0.01, 1.5)
    n_bins    = max(int(text_span / bin_w) + 1, 1)
    hist, edges = np.histogram(xmids, bins=n_bins, range=(lo, hi))

    zone_lo = float(np.percentile(xmids, 10))
    zone_hi = float(np.percentile(xmids, 90))

    best_start = best_len = cur_start = cur_len = 0
    for idx in range(len(hist)):
        bin_centre = (edges[idx] + edges[idx + 1]) / 2
        if hist[idx] == 0 and zone_lo <= bin_centre <= zone_hi:
            if cur_len == 0: cur_start = idx
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start = cur_len, cur_start
        else:
            cur_len = 0

    gutter_pt = best_len * bin_w
    word_w    = doc_stats["word_w"]

    if gutter_pt < word_w * 0.8:
        margin = (page_w - (hi - lo)) / 2
        return [(float(lo) - margin * 0.1, float(hi) + margin * 0.1)]

    gutter_lo = float(edges[best_start])
    gutter_hi = float(edges[best_start + best_len])
    left_n    = int((xmids < gutter_lo).sum())
    right_n   = int((xmids > gutter_hi).sum())
    total     = len(xmids)

    if left_n < total * 0.15 or right_n < total * 0.15:
        margin = (page_w - (hi - lo)) / 2
        return [(float(lo) - margin * 0.1, float(hi) + margin * 0.1)]

    margin = (page_w - (hi - lo)) / 2 * 0.1
    return [(float(lo) - margin, gutter_lo),
            (gutter_hi,          float(hi) + margin)]


def _assign_column(cap_x0, cap_x1, columns, page_w):
    if len(columns) == 1:
        return columns[0]
    centre = (cap_x0 + cap_x1) / 2
    for col in columns:
        if col[0] <= centre <= col[1]:
            return col
    return (columns[0][0], columns[-1][1])  # spans both → full width


# ─── Top boundary finder ─────────────────────────────────────────────────────

def _find_top_boundary(words: list, cap_y_top: float,
                       header_bottom: float,
                       col_x0: float, col_x1: float,
                       doc_stats: dict) -> float:
    above = [w for w in words
             if w["bottom"] < cap_y_top - 2
             and w["top"]   > header_bottom
             and col_x0 <= (w["x0"] + w["x1"]) / 2 <= col_x1]
    if not above:
        return header_bottom

    lns = _lines_from_words(above, doc_stats["line_tol"])
    all_splits = [(lns[0]["top"] - header_bottom, header_bottom)]
    for k in range(len(lns) - 1):
        g = lns[k + 1]["top"] - lns[k]["bottom"]
        all_splits.append((g, lns[k]["bottom"]))

    best_gap, split_y = max(all_splits, key=lambda x: x[0])
    if best_gap >= doc_stats["sig_gap"]:
        return split_y
    return lns[-1]["bottom"]   # body text runs to caption → no figure above


# ─── Public API ──────────────────────────────────────────────────────────────

def extract_figures_from_pdf(pdf_path: str) -> list[dict]:
    """
    Extract all figures from *pdf_path* and return a list of dicts:
        label, caption, data (PNG bytes), width, height, page
    Figures are numbered globally as "Fig 1", "Fig 2", … in document order.
    Returns [] on any import/runtime error.
    """
    try:
        import pdfplumber
        from pdf2image import convert_from_path
        from PIL import Image
    except ImportError as e:
        print(f"[figure_extractor] missing dependency: {e}")
        return []

    figures: list[dict] = []
    seen_hashes: set    = set()
    # Global counter so labels are "Fig 1", "Fig 2", … across all pages
    global_idx = 0

    try:
        with pdfplumber.open(pdf_path) as plumb:
            doc_stats = _compute_doc_stats(plumb)

            # Pre-filter: only process pages that mention a figure caption
            figure_page_idxs = [
                pg_idx
                for pg_idx, page in enumerate(plumb.pages)
                if re.search(r'\bfig(?:ure)?\.?\s*\d+|\bfigure\s+\d+',
                             page.extract_text() or "", re.IGNORECASE)
            ]

            for pg_idx in figure_page_idxs:
                page   = plumb.pages[pg_idx]
                page_no = pg_idx + 1
                pt_w, pt_h = page.width, page.height
                words  = page.extract_words(keep_blank_chars=False) or []

                captions = _find_captions(words, pt_w, doc_stats)
                if not captions:
                    continue

                header_bottom, footer_top = _detect_header_footer(
                    words, pt_h, doc_stats)
                columns = _detect_columns(
                    words, pt_w, header_bottom, footer_top, doc_stats)

                # Render page once at DPI resolution
                rendered = convert_from_path(
                    pdf_path, dpi=DPI,
                    first_page=page_no, last_page=page_no,
                )
                if not rendered:
                    continue
                arr = np.array(rendered[0])
                ph_px, pw_px = arr.shape[:2]
                scale_x = pw_px / pt_w
                scale_y = ph_px / pt_h

                min_fig_h_px = int(doc_stats["word_h"] * scale_y * 8)
                min_fig_w_px = int(doc_stats["word_w"] * scale_x * 3)

                # Assign column to each caption
                for cap in captions:
                    cap["col"] = _assign_column(
                        cap["x0"], cap["x1"], columns, pt_w)

                for idx, cap in enumerate(captions):
                    col_x0_pt, col_x1_pt = cap["col"]
                    cap_y_top = cap["y_top"]
                    cap_y_bot = cap["y_bottom"]

                    # Preceding caption in same column (for top boundary)
                    prev_same = next(
                        (captions[k] for k in range(idx - 1, -1, -1)
                         if captions[k]["col"] == cap["col"]), None)

                    top_pt = (prev_same["y_bottom"] + 2
                              if prev_same is not None
                              else _find_top_boundary(
                                  words, cap_y_top, header_bottom,
                                  col_x0_pt, col_x1_pt, doc_stats))

                    top_px = max(0,     int(top_pt    * scale_y))
                    bot_px = min(ph_px, int(cap_y_top * scale_y))
                    x0_px  = max(0,     int(col_x0_pt * scale_x))
                    x1_px  = min(pw_px, int(col_x1_pt * scale_x))

                    crop = arr[top_px:bot_px, x0_px:x1_px]

                    # Caption-above fallback: try below if crop is tiny
                    if crop.shape[0] < min_fig_h_px:
                        next_same = next(
                            (captions[k] for k in range(idx + 1, len(captions))
                             if captions[k]["col"] == cap["col"]), None)
                        next_top_pt = (next_same["y_top"]
                                       if next_same else footer_top)
                        top2_px = min(ph_px, int(cap_y_bot * scale_y) + 2)
                        bot2_px = min(ph_px, int(next_top_pt * scale_y))
                        crop_below = arr[top2_px:bot2_px, x0_px:x1_px]
                        crop = (crop_below
                                if crop_below.shape[0] > crop.shape[0]
                                else crop)

                    if (crop.shape[0] < min_fig_h_px
                            or crop.shape[1] < min_fig_w_px):
                        continue   # too small — skip

                    # Deduplicate by pixel hash
                    h = hash(crop.tobytes())
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)

                    # Convert to PNG bytes
                    pil = Image.fromarray(crop)
                    buf = io.BytesIO()
                    pil.save(buf, format="PNG")
                    png_bytes = buf.getvalue()

                    global_idx += 1
                    figures.append({
                        "label":   f"Fig {global_idx}",
                        "caption": cap["caption_text"],
                        "data":    png_bytes,
                        "width":   pil.width,
                        "height":  pil.height,
                        "page":    page_no,
                    })

    except Exception as e:
        print(f"[figure_extractor] runtime error: {e}")
        import traceback; traceback.print_exc()

    return figures
