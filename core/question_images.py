"""
Cut an exam PDF into one image per whole question.

The text layer of many papers is wrong (alpha stored as "a", matrix brackets as
"e" and "o"), so each question is a picture of the page. Text is only used to find
question numbers and dotted answer lines, and as a rough draft for the AI reader.

    from core.question_images import extract_questions
    extract_questions("cleaned.pdf", "out_folder")

Output: questions/q01.png ..., preview/pNN.png (question borders), questions.json,
and for core/question_text.py: strips/ (each question page by page), draft/ (PDF text)
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

DPI = 200
SCALE = DPI / 72  # points -> pixels
PREVIEW_DPI = 80
TOP, BARCODE_TOP, BOTTOM, SIDE = 54, 60, 62, 40  # margins, in points
MAX_GAP, KEPT_GAP = 22, 14  # blank space taller than MAX_GAP shrinks to KEPT_GAP
INK = 225  # pixels darker than this count as printed

COVER = re.compile(r"\bINSTRUCTIONS\b|You must answer on|This document consists of|This document has")
SKIP_PAGE = re.compile(
    r"BLANK PAGE|^\s*Additional page\b|Periodic Table of (the )?Elements|Important values, constants",
    re.I | re.M,
)
FURNITURE = re.compile(r"\[?Turnover\]?|Question\d+(starts|begins)onpage\d+\.?", re.I)
COLORS = [(0.9, 0, 0), (0, 0.3, 0.9)]


class NoQuestionsFound(ValueError):
    pass


def _rows(page: fitz.Page) -> list[dict]:
    """Characters grouped into rows by baseline (bounding boxes are unreliable)."""
    chars = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            if line["dir"][0] < 0.9:
                continue
            for span in line["spans"]:
                for ch in span["chars"]:
                    if not ch["c"].isspace():
                        x, y = ch["origin"]
                        chars.append((y, x, ch["c"], ch["bbox"][2], span["size"]))
    rows: list[dict] = []
    for y, x, c, x1, size in sorted(chars):
        if not rows or y - rows[-1]["y"] > 1.0:
            rows.append({"y": y, "chars": []})
        rows[-1]["chars"].append((x, c, x1, size))
    for r in rows:
        r["chars"].sort()
        r["text"] = "".join(c[1] for c in r["chars"])
    return rows


def _number(row: dict) -> tuple[int, float, float] | None:
    """(number, x, font size) if the row starts with a number in the left margin."""
    chars = row["chars"]
    digits = ""
    for i, (x, c, x1, size) in enumerate(chars):
        if not (c.isascii() and c.isdigit()) or (i and x - chars[i - 1][2] > 2):
            break
        digits += c
    if not 1 <= len(digits) <= 2 or not 8 <= chars[0][3] <= 16:
        return None
    if not SIDE <= chars[0][0] <= 75:
        return None
    rest = chars[len(digits):]
    if rest and rest[0][0] - chars[len(digits) - 1][2] < 2:
        return None  # "1.5", "25cm": not a question number
    return int(digits), chars[0][0], chars[0][3]


def _answer_line(row: dict) -> tuple[float, float] | None:
    """x-range of the dots if the row is nothing but dots and an optional [marks]."""
    dots = [c for c in row["chars"] if c[1] in "._\u2026"]
    if len(dots) < 30 or not re.fullmatch(r"[._\u2026]+(\[(Total:)?\d+\])?", row["text"]):
        return None
    if any(b[0] - a[2] > 10 for a, b in zip(dots, dots[1:])):
        return None  # several separate blanks: part of the question's layout
    return dots[0][0], dots[-1][2]


def _draft(rows: list[dict], y0: float, y1: float) -> str:
    """The PDF's own (unreliable) text between two heights."""
    lines = []
    for r in rows:
        if not y0 <= r["y"] <= y1 or _answer_line(r) or FURNITURE.fullmatch(r["text"]):
            continue
        line, right = "", None
        for x, c, x1, _ in r["chars"]:
            line += (" " if right is not None and x - right > 1 else "") + c
            right = x1
        lines.append(line)
    return "\n".join(lines)


def _page_image(page: fitz.Page, rows: list[dict]) -> np.ndarray:
    pix = page.get_pixmap(dpi=DPI, alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()
    for r in rows:
        if FURNITURE.fullmatch(r["text"]):
            size = r["chars"][0][3]
            img[int((r["y"] - size) * SCALE) : int((r["y"] + size * 0.4) * SCALE)] = 255
            continue
        line = _answer_line(r)
        if line:
            y0, y1 = int((r["y"] - 3) * SCALE), int((r["y"] + 2) * SCALE) + 1
            img[y0:y1, int((line[0] - 1) * SCALE) : int((line[1] + 1) * SCALE)] = 255
    return img


def _cut_above(ink: np.ndarray, y: int, floor: int) -> int:
    """Nearest blank strip above the first line of a question."""
    need = int(2 * SCALE)
    while y > floor:
        if not ink[max(floor, y - need) : y].any():
            return y
        y -= 1
    return floor


def _find_regions(doc: fitz.Document) -> tuple[dict[int, list], dict[int, np.ndarray]]:
    regions: dict[int, list] = {}
    images: dict[int, np.ndarray] = {}
    current, left = 0, None
    for page in doc:
        raw = page.get_text()
        if (page.number == 0 and COVER.search(raw)) or SKIP_PAGE.search(raw):
            continue
        if page.rotation:
            page.remove_rotation()
        w, h = page.rect.width, page.rect.height
        rows = _rows(page)
        barcode = any(
            s["size"] <= 5 and s["origin"][1] < 80
            for b in page.get_text("dict")["blocks"]
            for l in b.get("lines", [])
            for s in l["spans"]
        )
        top, bottom = (BARCODE_TOP if barcode else TOP), h - BOTTOM
        notice = page.search_for("Permission to reproduce items") or page.search_for(
            "To avoid the issue of disclosure"
        )
        if notice:
            bottom = min(bottom, min(r.y0 for r in notice) - 8)

        starts = []
        for r in rows:
            if not top < r["y"] < bottom:
                continue
            found = _number(r)
            if not found:
                continue
            number, x, size = found
            ok = number == 1 if not current else current < number <= current + 2
            if ok and (left is None or abs(x - left) < 8):
                left = x if left is None else left
                current = number
                starts.append((number, r["y"] - size * 0.8))
        previous = min((n for n, _ in starts), default=current + 1) - 1
        if not current:
            continue

        img = _page_image(page, rows)
        body = img[:, int(SIDE * SCALE) : int((w - SIDE) * SCALE)]
        ink = (body.min(axis=2) < INK).any(axis=1)
        ptop, pbottom = int(top * SCALE), max(int(top * SCALE), int(bottom * SCALE))
        images[page.number] = img

        cuts = [(n, _cut_above(ink, int(y * SCALE), ptop)) for n, y in starts]
        if previous >= 1 and regions:
            cuts.insert(0, (max(regions), ptop))
        for i, (n, y0) in enumerate(cuts):
            y1 = cuts[i + 1][1] if i + 1 < len(cuts) else pbottom
            inked = np.flatnonzero(ink[y0:y1])
            if len(inked):
                regions.setdefault(n, []).append(
                    (page.number, y0 + int(inked[0]), y0 + int(inked[-1]) + 1)
                )
    return regions, images


def _squeeze(img: np.ndarray) -> np.ndarray:
    """Close up the blank space left for answers."""
    blank = ~(img.min(axis=2) < INK).any(axis=1)
    keep = np.ones(len(blank), bool)
    start = None
    for y, b in enumerate([*blank, False]):
        if b and start is None:
            start = y
        elif not b and start is not None:
            if y - start > MAX_GAP * SCALE:
                keep[start + int(KEPT_GAP * SCALE) : y] = False
            start = None
    return img[keep]


def extract_questions(src: str | Path, out_dir: str | Path) -> dict:
    src, out_dir = Path(src), Path(out_dir)
    with fitz.open(src) as doc:
        regions, images = _find_regions(doc)
        if not regions:
            raise NoQuestionsFound(
                "No question numbers found. Mark schemes and scanned PDFs are not supported."
            )
        for sub in ("questions", "preview", "strips", "draft"):  # clear results of an earlier run
            shutil.rmtree(out_dir / sub, ignore_errors=True)
            (out_dir / sub).mkdir(parents=True)

        pad, gap = int(10 * SCALE), int(KEPT_GAP * SCALE)
        questions = []
        for n, parts in sorted(regions.items()):
            strips, draft = [], []
            for p, y0, y1 in parts:
                im = images[p]
                side = int(SIDE * SCALE)
                strips.append(_squeeze(im[y0:y1, side : im.shape[1] - side]))
                Image.fromarray(
                    np.pad(strips[-1], ((pad, pad), (pad, pad), (0, 0)), constant_values=255)
                ).save(out_dir / f"strips/q{n:02d}_s{len(strips):02d}.png")
                draft.append(_draft(_rows(doc[p]), y0 / SCALE, y1 / SCALE))
            (out_dir / f"draft/q{n:02d}.md").write_text("\n\n".join(draft), encoding="utf-8")
            width = max(s.shape[1] for s in strips)
            height = sum(len(s) for s in strips) + gap * (len(strips) - 1)
            sheet = np.full((height + 2 * pad, width + 2 * pad, 3), 255, np.uint8)
            y = pad
            for s in strips:
                sheet[y : y + len(s), pad : pad + s.shape[1]] = s
                y += len(s) + gap
            cols = np.flatnonzero((sheet.min(axis=2) < INK).any(axis=0))
            sheet = sheet[:, max(0, cols[0] - pad) : cols[-1] + pad]
            name = f"questions/q{n:02d}.png"
            Image.fromarray(sheet).save(out_dir / name, dpi=(DPI, DPI))
            questions.append({"number": n, "image": name, "pages": sorted({p + 1 for p, *_ in parts})})

        previews = []
        for p in sorted(images):
            page = doc[p]
            w = page.rect.width
            for n, parts in regions.items():
                for q, y0, y1 in parts:
                    if q == p:
                        box = fitz.Rect(SIDE, y0 / SCALE - 3, w - SIDE, y1 / SCALE + 3)
                        page.draw_rect(box, color=COLORS[n % 2], width=1.5)
            name = f"preview/p{p + 1:02d}.png"
            page.get_pixmap(dpi=PREVIEW_DPI).save(out_dir / name)
            previews.append({"page": p + 1, "image": name})

    numbers = [q["number"] for q in questions]
    missing = sorted(set(range(1, max(numbers) + 1)) - set(numbers))
    result = {"source": src.name, "questions": questions, "previews": previews, "missing": missing}
    (out_dir / "questions.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result
