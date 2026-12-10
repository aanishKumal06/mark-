"""
Django PDF vector watermark remover.

Removes ONLY host overlays matching FOOTER_PHRASES / WATERMARK_MARKERS.
Does not use PDF redaction (that can erase real exam questions).
"""

from __future__ import annotations

import re
from pathlib import Path

import fitz

# Strict allowlist — only these host overlays are removed.
FOOTER_PHRASES = (
    "PapaCambridge",
    "papacambridge.com",
    "Downloaded from PapaCambridge",
    "Source: papacambridge.com",
    "Licensed for hosting",
    "Re-uploading, mirroring",
    "Trace ID:",
    "https://xtremepape.rs/",
)

WATERMARK_MARKERS = (
    "FormXob.pcm",
    "gRLs0",
    "PapaCambridge",
    "papacambridge",
    "Downloaded from PapaCambridge",
    "https://xtremepape.rs/",
)

_HOST_STRING_RE = re.compile(
    r"papacambridge|trace id|licensed for hosting|re-uploading|downloaded from|xtremepape",
    re.I,
)


def _skip_pdf_string(text: str, i: int) -> int:
    n = len(text)
    if i >= n:
        return i
    if text[i] == "(":
        i += 1
        while i < n:
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == ")":
                return i + 1
            i += 1
        return n
    if text[i] == "<" and (i + 1 >= n or text[i + 1] != "<"):
        end = text.find(">", i + 1)
        return n if end < 0 else end + 1
    return i


def _is_operator_token(text: str, i: int, op: str) -> bool:
    end = i + len(op)
    if text[i:end] != op:
        return False
    before_ok = i == 0 or text[i - 1] in " \t\r\n"
    after_ok = end == len(text) or text[end] in " \t\r\n"
    return before_ok and after_ok


def _q_groups(text: str) -> list[tuple[int, int]]:
    groups: list[tuple[int, int]] = []
    stack: list[int] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] in "()":
            i = _skip_pdf_string(text, i) if text[i] == "(" else i + 1
            continue
        if text[i] == "<":
            nxt = _skip_pdf_string(text, i)
            i = nxt if nxt > i else i + 1
            continue
        if _is_operator_token(text, i, "q"):
            stack.append(i)
            i += 1
            continue
        if _is_operator_token(text, i, "Q") and stack:
            start = stack.pop()
            groups.append((start, i + 1))
            i += 1
            continue
        i += 1
    return groups


def _has_real_page_content(chunk: str) -> bool:
    """True if this q/Q group also draws exam content (must keep)."""
    if re.search(r"/R\d+\s+\d+(?:\.\d+)?\s+Tf", chunk):
        return True
    if re.search(r"/(?!FormXob\.pcm\b)\S+\s+Do\b", chunk):
        return True
    for match in re.finditer(r"\((?:\\.|[^\\)])*\)", chunk):
        s = match.group(0)
        if _HOST_STRING_RE.search(s):
            continue
        if len(s) > 4:
            return True
    return False


def _is_watermark_only_group(chunk: str) -> bool:
    if not any(marker in chunk for marker in WATERMARK_MARKERS):
        return False
    return not _has_real_page_content(chunk)


def _strip_watermark_groups(text: str) -> tuple[str, int]:
    groups = _q_groups(text)
    marked = [(s, e) for s, e in groups if _is_watermark_only_group(text[s:e])]
    outer: list[tuple[int, int]] = []
    for start, end in marked:
        nested = any(
            other_start <= start and end <= other_end and (other_start, other_end) != (start, end)
            for other_start, other_end in marked
        )
        if not nested:
            outer.append((start, end))
    removed = 0
    for start, end in sorted(outer, reverse=True):
        text = text[:start] + text[end:]
        removed += 1
    return text, removed


def _strip_footer_phrase_ops(text: str) -> str:
    """Remove text ops that contain FOOTER_PHRASES only. No PDF redaction."""
    patterns: list[re.Pattern[str]] = []
    for phrase in FOOTER_PHRASES:
        escaped = re.escape(phrase)
        flexible = (
            escaped.replace(r"\.", r"(?:\.|\\056)")
            .replace(r"\-", r"(?:-|\\055)")
            .replace(r"\ ", r"(?:\s|\\040)*")
        )
        patterns.append(
            re.compile(
                rf"BT\b(?:(?!BT\b).)*?(?:{re.escape(phrase)}|{flexible}).*?ET\b",
                re.I | re.S,
            )
        )
        patterns.append(
            re.compile(
                rf"\((?:\\.|[^\\)])*(?:{re.escape(phrase)}|{flexible})(?:\\.|[^\\)])*\)\s*Tj\s*",
                re.I,
            )
        )

    new = text
    for pat in patterns:
        new = pat.sub("", new)
    return new


def _clear_metadata(doc: fitz.Document) -> None:
    meta = doc.metadata or {}
    doc.set_metadata({k: "" for k in meta})


def _strip_page_stream(page: fitz.Page) -> int:
    contents = page.get_contents()
    if not contents:
        return 0
    removed = 0
    for xref in contents:
        raw = page.parent.xref_stream(xref)
        if not raw:
            continue
        text = raw.decode("latin-1", errors="replace")
        new, count = _strip_watermark_groups(text)
        new = _strip_footer_phrase_ops(new)
        removed += count
        if new != text:
            page.parent.update_stream(xref, new.encode("latin-1", errors="replace"))
    return removed


def remove_watermarks(src: str | Path, dst: str | Path) -> dict:
    """Remove vector host watermarks. Only FOOTER_PHRASES / WATERMARK_MARKERS."""
    src, dst = Path(src), Path(dst)
    if src.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")
    doc = fitz.open(src)
    stamps = 0
    for page in doc:
        stamps += _strip_page_stream(page)
    _clear_metadata(doc)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Do not use clean=True — it can rewrite transforms and hide questions.
    doc.save(dst, garbage=4, deflate=True)
    pages = doc.page_count
    doc.close()
    return {
        "mode": "vector",
        "pages": pages,
        "stamps_removed": stamps,
        "output": str(dst),
    }


def remove_pdf_watermarks_vector(src: str | Path, dst: str | Path) -> dict:
    return remove_watermarks(src, dst)


def process_file(src: str | Path, dst: str | Path) -> dict:
    return remove_watermarks(src, dst)
