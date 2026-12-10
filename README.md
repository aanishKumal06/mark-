# Django / Python PDF watermark remover (vector mode)

Tuned for PapaCambridge-style PDFs (diagonal FormXob.pcm stamps, faint
outline drawings, and host footer band). Verified against `9700_s26_ci_31.pdf`
and `9700_s26_qp_23.pdf`.

## Features

- **Vector mode (PDF):** strips only `FOOTER_PHRASES` / `WATERMARK_MARKERS` (Form stamps, `gRLs0`, PapaCambridge footer). Keeps exam questions. No PDF redaction.
- Simple Django upload page: upload PDF → view or download cleaned file
- CLI: `demo_clean_pdf.py`

## Setup

```bash
cd D:\opp\new
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000/

## Standalone (copy into another repo)

Two portable files (only need `pip install PyMuPDF`):

| File | Role |
|------|------|
| `watermark_core.py` | Core removal logic |
| `main.py` | CLI entry point |

```bash
python main.py input.pdf
python main.py input.pdf -o cleaned.pdf
```

From Python:

```python
from watermark_core import remove_watermarks
remove_watermarks("input.pdf", "output.pdf")
```

## Clean a PDF (CLI)

```bash
python demo_clean_pdf.py
# writes 9700_s26_ci_31_cleaned.pdf
```

Or:

```bash
python demo_clean_pdf.py path/to/file.pdf -o media/outputs/cleaned.pdf
```

## Django UI

1. Start the server (`python manage.py runserver`)
2. Open http://127.0.0.1:8000/
3. Choose a PDF → **Remove watermarks**
4. **View PDF** or **Download PDF**

## Project layout

```
manage.py
demo_clean_pdf.py
requirements.txt
9700_s26_ci_31.pdf
config/
remover/
  watermark_remover.py
  views.py / forms.py / urls.py
  templates/remover/home.html
media/uploads|outputs/
```

## Notes

- Removes **only** the listed host markers — not exam questions, diagrams, or Cambridge copyright.
- Does **not** use PyMuPDF redaction (that was deleting MCQ content on some papers).
- Use cleaned files only in ways that respect the document owner's rights and license terms.
