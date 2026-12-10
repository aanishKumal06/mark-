"""
Turn one cropped question into Markdown with Gemini.

    read_question(job_dir, 1)        ask Gemini (cached afterwards)
    set_image(job_dir, 1, 2, True)   show section 2 as an image instead of text

The PDF's own text is only a hint (it stores alpha as "a"); the crop is the truth.
Sections that may be wrong, and all diagrams, become images cut from the crop.

Output in <job>/final: q01.md, questions.md, images/
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Literal

import numpy as np
from dotenv import dotenv_values
from PIL import Image
from pydantic import BaseModel

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
DEFAULT_MODEL = "gemini-2.5-flash"
BLOCK_MATH = "$$\n{}\n$$"  # how a display equation is written for the other app
INK = 225
RETRY_WAITS = (5, 15, 30)
_lock = threading.Lock()


class ReadError(Exception):
    """Message is safe to show to the user."""


class Section(BaseModel):
    type: Literal["text", "equation", "table", "figure"]
    content: str
    sure: bool
    image_number: int
    box_2d: list[int]


class Reply(BaseModel):
    sections: list[Section]


class Verdict(BaseModel):
    index: int
    difference: str
    correct: bool


class Check(BaseModel):
    verdicts: list[Verdict]
    missing: str


READ_PROMPT = r"""The image(s) show ONE exam question, in order. Transcribe it into ordered sections.

Types:
- text: one paragraph, list item, question part or answer option. Inline maths in $...$ LaTeX.
- equation: an equation on its own line(s) with no words (a line such as "Let $x=1$" is text). LaTeX only, without $ signs. Keep consecutive
  equations together in one section using \begin{aligned}...\end{aligned}.
- table: a simple table as a Markdown table. If it has merged cells, or diagrams in cells,
  set sure=false.
- figure: a diagram, graph, photo, map, or any drawn chemical structure (bonds, rings,
  dot-and-cross, apparatus). Include its labels and caption in the box. content = "".

Rules:
- Copy exactly what is printed. Never solve, correct, shorten or add anything.
- Keep question numbers, part labels like (a)(i), options A B C D and marks like [5]. A mark
  printed beside or under an equation, table or answer space is its own text section.
- LaTeX commands only inside $...$. In normal text use **bold** and *italic* as printed, and
  the characters ✓ ✗.
- Square roots: look at where the bar ends. \sqrt{3\pi} and \sqrt{3}\pi are different.
- Never repeat text that is inside a figure's box.
- Use standard KaTeX LaTeX. Formulae in text: $\mathrm{H_2O}$. Vectors and matrices in bold
  as printed: $\mathbf{A}$.
- Dotted answer blanks inside a sentence: write ______.
- sure = false if any character is hard to read or the maths may be wrong.
- image_number: 1 for the first image. box_2d: [ymin, xmin, ymax, xmax], 0-1000, tight around
  the whole section in that image.

A draft from the PDF's text layer follows. It is UNRELIABLE (Greek letters, powers, brackets and
fractions are often wrong). Use it for spelling only; the image always wins.

DRAFT:
"""

CHECK_PROMPT = r"""You are proofreading a transcription of one exam question. The full question
images come first, then enlarged crops of the sections that contain maths, then the numbered
sections. Assume there is a mistake and look for it. Compare symbol by symbol with the enlarged
crop: Greek letters, powers, indices, signs, fractions, brackets, matrices, limits, bold vectors,
numbers, units.

Square roots: find where the horizontal bar ENDS. Everything under the bar belongs inside
\sqrt{...}; anything after it belongs outside. \sqrt{3\pi} and \sqrt{3}\pi are different.

Give one verdict per section. First write `difference`: what is printed versus what was
transcribed, or "" if they match. correct = false if the meaning or any symbol differs.
Ignore spacing, fonts, bold text, line breaks and dotted answer lines.
missing: briefly name any printed content not covered by a section, otherwise "". Figures are
listed as [figure] and count as covered.

SECTIONS:
"""


def _settings() -> tuple[str, str]:
    env = dotenv_values(ENV_FILE) if ENV_FILE.is_file() else {}
    key = (env.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    model = (env.get("GEMINI_MODEL") or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    if not key:
        raise ReadError("No Gemini key. Add GEMINI_API_KEY to the .env file, then try again.")
    return key, model


def _ask(contents: list[str | bytes], schema: type[BaseModel], think: int):
    """One Gemini call (text and PNG parts) returning a `schema` object."""
    key, model = _settings()

    from google import genai
    from google.genai import errors, types

    config = {
        "temperature": 0,
        "max_output_tokens": 16384,
        "response_mime_type": "application/json",
        "response_schema": schema,
        "http_options": types.HttpOptions(timeout=120_000),
    }
    if model.startswith("gemini-2.5-flash"):
        config["thinking_config"] = types.ThinkingConfig(thinking_budget=think)
    parts = [
        types.Part.from_bytes(data=c, mime_type="image/png") if isinstance(c, bytes) else c
        for c in contents
    ]
    client = genai.Client(api_key=key)
    for wait in (*RETRY_WAITS, None):
        try:
            reply = client.models.generate_content(
                model=model,
                contents=parts,
                config=types.GenerateContentConfig(**config),
            )
            return schema.model_validate_json(reply.text or "")
        except errors.APIError as exc:
            if exc.code in (429, 500, 502, 503, 504) and wait:
                time.sleep(wait)
                continue
            raise ReadError(f"Gemini error {exc.code}: {exc.message}") from exc
        except ValueError as exc:
            raise ReadError("Gemini's reply could not be read. Try again.") from exc
        except Exception as exc:  # network trouble
            raise ReadError(f"Could not reach Gemini ({type(exc).__name__}).") from exc


# In JSON "\beta" must be written "\\beta". When the model forgets, the parser turns
# the start of the command into a control character; put the backslash back.
_ESCAPES = {
    "\x08": ("b", r"eta|ar|egin|inom|oldsymbol|ig|ullet|ot"),
    "\x0c": ("f", r"rac|orall"),
    "\t": ("t", r"imes|heta|an|au|ext|o|ilde|riangle|frac|op"),
    "\r": ("r", r"ho|ight|angle|m|ceil|floor"),
    "\n": ("n", r"eq|abla|otin|u|eg|mid"),
}
_MATH = re.compile(r"(\$\$.+?\$\$|(?<!\\)\$[^$\n]+?(?<!\\)\$)", re.S)
_SYMBOLS = {r"\checkmark": "\u2713", r"\times": "\u00d7", r"\rightarrow": "\u2192", r"\degree": "\u00b0"}


def _clean(text: str, kind: str) -> str:
    for char, (letter, rest) in _ESCAPES.items():
        end = r"(?![a-zA-Z])" if char == "\n" else ""
        text = re.sub(f"{char}(?=(?:{rest}){end})", lambda _: "\\" + letter, text)
    text = text.replace("\t", " ").strip()
    if kind == "equation":
        return _bare(text)
    # LaTeX commands outside $...$ would show up as code
    parts = _MATH.split(text)
    for i in range(0, len(parts), 2):
        s = re.sub(r"\\(?:textbf|mathbf)\{([^{}]*)\}", r"**\1**", parts[i])
        s = re.sub(r"\\(?:textit|emph|mathit)\{([^{}]*)\}", r"*\1*", s)
        s = re.sub(r"\\(?:textsf|textrm|text|mathrm)\{([^{}]*)\}", r"\1", s)
        for command, symbol in _SYMBOLS.items():
            s = s.replace(command, symbol)
        parts[i] = re.sub(r"(?:[._\u2026] ?){6,}", "______ ", s)
    return "".join(parts).strip()


def _stray_latex(text: str) -> bool:
    return any(re.search(r"\\[a-zA-Z]{2,}", s) for s in _MATH.split(text)[::2])


# Gemini misreads where a root's bar ends, and misses it when proofreading too, so
# a root touching another factor (\sqrt{3}\pi or \sqrt{3\pi}) is never trusted.
_ROOT_THEN_FACTOR = re.compile(
    r"\\sqrt\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}\s*"
    r"(?:[a-zA-Z0-9]|\\(?:pi|theta|alpha|beta|gamma|lambda|mu|phi|omega|sigma|rho)(?![a-zA-Z]))"
)
_ROOT_OF_PRODUCT = re.compile(r"\\sqrt\s*(?:\[[^\]]*\])?\s*\{\s*\d+\s*(?:[a-zA-Z]|\\[a-zA-Z]+)")


def _doubtful(kind: str, text: str) -> bool:
    """Content that must not be trusted as text, whatever the AI says."""
    if _ROOT_THEN_FACTOR.search(text) or _ROOT_OF_PRODUCT.search(text):
        return True
    if kind == "equation":  # plain words inside maths would lose their spaces
        maths = re.sub(r"\\(?:text|textbf|mathrm|operatorname)\{[^{}]*\}|\\(?:begin|end)\{[^{}]*\}", "", text)
        return bool(re.search(r"[a-zA-Z]{3,}", re.sub(r"\\[a-zA-Z]+", " ", maths)))
    return _stray_latex(text)


def _join_figures(sections: list[dict]) -> list[dict]:
    """Neighbouring figures (a diagram and its key, or panels) are one picture."""
    out: list[dict] = []
    for s in sections:
        last = out[-1] if out else None
        if (
            last and last["type"] == s["type"] == "figure" and last["strip"] == s["strip"]
            and len(last["box"]) == len(s["box"]) == 4
        ):
            a, b = last["box"], s["box"]
            last["box"] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
        else:
            out.append(s)
    return out


_MARKS = re.compile(r"\[(?:Total:\s*)?\d+\]")


def _lost_marks(draft: str, sections: list[dict]) -> list[str]:
    """Marks such as [5] printed in the PDF but absent from the result."""
    left = [re.sub(r"\s", "", m) for m in _MARKS.findall(draft)]
    for m in _MARKS.findall("\n".join(s["content"] for s in sections)):
        m = re.sub(r"\s", "", m)
        if m in left:
            left.remove(m)
    return left


def _zoom(strips: list[Path], section: dict) -> bytes | None:
    """An enlarged PNG of one section for proofreading."""
    if not _valid_box(section, strips):
        return None
    page = np.asarray(Image.open(strips[section["strip"] - 1]).convert("RGB"))
    try:
        im = Image.fromarray(crop(page, section["box"], section["type"] == "text"))
    except ReadError:
        return None
    out = io.BytesIO()
    im.resize((im.width * 2, im.height * 2), Image.LANCZOS).save(out, "PNG")
    return out.getvalue()


def _bare(latex: str) -> str:
    return re.sub(r"^\s*(\$\$?|\\\[)|(\$\$?|\\\])\s*$", "", latex).strip()


def _valid_box(section: dict, strips: list[Path]) -> bool:
    b = section["box"]
    return (
        1 <= section["strip"] <= len(strips)
        and len(b) == 4
        and all(0 <= v <= 1000 for v in b)
        and b[2] - b[0] >= 3
        and b[3] - b[1] >= 3
    )


def crop(image: np.ndarray, box: list[int], full_width: bool) -> np.ndarray:
    """Cut a 0-1000 box out, moving each edge outwards to blank space so nothing is sliced."""
    h, w = image.shape[:2]
    y0, x0, y1, x1 = (int(b * s / 1000) for b, s in zip(box, (h, w, h, w)))
    if full_width:
        x0, x1 = 0, w
    ink = image.min(axis=2) < INK

    def outward(lines: np.ndarray, pos: int, step: int, need: int = 8) -> int:
        blank = 0
        limit = pos + step * int(0.08 * len(lines) + 20)
        while 0 <= pos < len(lines) and pos != limit:
            blank = 0 if lines[pos] else blank + 1
            if blank >= need:
                break
            pos += step
        return min(max(pos, 0), len(lines) - 1)

    for _ in range(2):  # a taller box can meet new ink at the sides, and the reverse
        rows = ink[:, x0 : x1 + 1].any(axis=1)
        y0, y1 = outward(rows, max(y0, 0), -1), outward(rows, min(y1, h - 1), 1)
        if not full_width:
            cols = ink[y0 : y1 + 1].any(axis=0)
            x0, x1 = outward(cols, max(x0, 0), -1), outward(cols, min(x1, w - 1), 1)
    part = image[y0 : y1 + 1, x0 : x1 + 1]
    found = part.min(axis=2) < INK
    rows, cols = np.flatnonzero(found.any(axis=1)), np.flatnonzero(found.any(axis=0))
    if not len(rows):
        raise ReadError("Gemini marked an empty area as content. Try again.")
    return np.pad(
        part[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1],
        ((10, 10), (10, 10), (0, 0)),
        constant_values=255,
    )


def _strips(job: Path, number: int) -> list[Path]:
    found = sorted((job / "strips").glob(f"q{number:02d}_s*.png"))
    if not found:
        raise ReadError("Upload this PDF again: it was cut with an older version.")
    return found


def _fingerprint(strips: list[Path]) -> str:
    digest = hashlib.sha256()
    for p in strips:
        digest.update(p.read_bytes())
    return digest.hexdigest()


def load(job: Path, number: int) -> dict | None:
    """The saved result, or None if unread or the question was cut differently since."""
    path = job / "text" / f"q{number:02d}.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        return data if data["fingerprint"] == _fingerprint(_strips(job, number)) else None
    except ReadError:
        return None


def _save(job: Path, data: dict) -> dict:
    """Write the JSON, the image crops and the Markdown files."""
    number = data["number"]
    strips = _strips(job, number)
    final = job / "final"
    crops, out = {}, []
    for i, s in enumerate(data["sections"]):
        s["image"] = None
        if s["as_image"]:
            page = np.asarray(Image.open(strips[s["strip"] - 1]).convert("RGB"))
            name = f"images/q{number:02d}_{i + 1}.png"
            crops[name] = crop(page, s["box"], s["type"] == "text")
            s["image"] = name
            out.append(f"![{s['type']}]({name})")
        elif s["type"] == "equation":
            out.append(BLOCK_MATH.format(s["content"]))
        else:
            out.append(s["content"])
    data["markdown"] = "\n\n".join(out)

    # every crop worked: now replace the earlier files
    (final / "images").mkdir(parents=True, exist_ok=True)
    (job / "text").mkdir(exist_ok=True)
    for old in (final / "images").glob(f"q{number:02d}_*.png"):
        old.unlink()
    for name, pixels in crops.items():
        Image.fromarray(pixels).save(final / name)
    (job / "text" / f"q{number:02d}.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (final / f"q{number:02d}.md").write_text(data["markdown"] + "\n", encoding="utf-8")
    whole = [p.read_text(encoding="utf-8") for p in sorted(final.glob("q[0-9]*.md"))]
    (final / "questions.md").write_text("\n---\n\n".join(whole), encoding="utf-8")
    return data


def read_question(job: Path, number: int, again: bool = False) -> dict:
    job = Path(job)
    if not again and (saved := load(job, number)):
        return saved
    strips = _strips(job, number)
    draft = job / "draft" / f"q{number:02d}.md"
    hint = draft.read_text(encoding="utf-8") if draft.is_file() else ""

    pages = [p.read_bytes() for p in strips]
    reply = _ask([*pages, READ_PROMPT + hint], Reply, think=0)
    sections = []
    for s in reply.sections:
        content = "" if s.type == "figure" else _clean(s.content, s.type)
        if s.type != "figure" and not content:
            continue
        sections.append(
            {"type": s.type, "content": content, "strip": s.image_number, "box": s.box_2d,
             "as_image": s.type == "figure"
             or (not s.sure and (s.type != "text" or "$" in content))
             or _doubtful(s.type, content)}
        )
    sections = _join_figures(sections)
    if not sections:
        raise ReadError("Gemini found no content in this question. Try again.")

    request, listing = [*pages], []
    for i, s in enumerate(sections):
        listing.append(f"[{i}] {'[figure]' if s['type'] == 'figure' else s['content']}")
        if s["type"] == "equation" or "$" in s["content"]:
            zoom = _zoom(strips, s)
            if zoom:
                request += [f"Enlarged crop of section [{i}]:", zoom]
    check = _ask([*request, CHECK_PROMPT + "\n".join(listing)], Check, think=4096)
    verdicts = {v.index: v for v in check.verdicts}
    warnings = []
    for i, s in enumerate(sections):
        v = verdicts.get(i)
        wrong = v and not v.correct and v.difference.strip()
        if s["type"] in ("equation", "table") or "$" in s["content"]:
            s["as_image"] = bool(s["as_image"] or wrong or not v)
        elif wrong:  # plain words: keep the text, tell the user
            warnings.append(v.difference.strip()[:150])
        s["can_image"] = _valid_box(s, strips)
        if s["as_image"] and not s["can_image"]:
            raise ReadError("Gemini gave a bad position for an image. Try again.")

    if not re.fullmatch(r"\W*(figures?|none|n/a)?\W*", check.missing, re.I):
        warnings.append("may be missing: " + check.missing.strip())
    if lost := _lost_marks(hint, sections):
        warnings.append("missing marks: " + ", ".join(lost))
    data = {"number": number, "fingerprint": _fingerprint(strips), "sections": sections,
            "warning": "; ".join(warnings)}
    with _lock:
        return _save(job, data)


def set_image(job: Path, number: int, index: int, as_image: bool) -> dict:
    with _lock:
        data = load(Path(job), number)
        if not data or not 0 <= index < len(data["sections"]):
            raise ReadError("Read this question first.")
        s = data["sections"][index]
        if s["type"] == "figure" or (as_image and not s["can_image"]):
            raise ReadError("This section cannot be changed.")
        s["as_image"] = as_image
        return _save(Path(job), data)
