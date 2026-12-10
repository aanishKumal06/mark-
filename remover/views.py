import io
import json
import uuid
import zipfile
from pathlib import Path

from django.conf import settings
from django.http import FileResponse, Http404, JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.views.decorators.clickjacking import xframe_options_sameorigin
from django.views.decorators.http import require_http_methods

from core import question_text
from core.question_images import extract_questions

from .forms import UploadForm
from .watermark_remover import process_file

ALLOWED_EXT = {".pdf"}


def _serve_output(filename: str, *, as_attachment: bool):
    safe = Path(filename).name
    path = Path(settings.MEDIA_ROOT) / "outputs" / safe
    if not path.exists() or not path.is_file():
        raise Http404("File not found")

    # Prefer a friendly download name: strip job id prefix "abc123_cleaned.pdf"
    download_name = safe
    if "_cleaned" in safe:
        download_name = "cleaned" + safe.split("_cleaned", 1)[1]

    content_type = "application/pdf" if path.suffix.lower() == ".pdf" else None
    return FileResponse(
        path.open("rb"),
        as_attachment=as_attachment,
        filename=download_name,
        content_type=content_type,
    )


@require_http_methods(["GET", "POST"])
def home(request):
    result = None
    error = None
    form = UploadForm()

    if request.method == "POST":
        form = UploadForm(request.POST, request.FILES)
        if form.is_valid():
            upload = form.cleaned_data["file"]
            name = Path(upload.name).name
            ext = Path(name).suffix.lower()
            if ext not in ALLOWED_EXT:
                error = "Please upload a PDF file (.pdf)."
            else:
                job_id = uuid.uuid4().hex[:12]
                upload_dir = Path(settings.MEDIA_ROOT) / "uploads"
                output_dir = Path(settings.MEDIA_ROOT) / "outputs"
                upload_dir.mkdir(parents=True, exist_ok=True)
                output_dir.mkdir(parents=True, exist_ok=True)

                src_path = upload_dir / f"{job_id}_{name}"
                with open(src_path, "wb") as fh:
                    for chunk in upload.chunks():
                        fh.write(chunk)

                out_name = f"{job_id}_cleaned{ext}"
                dst_path = output_dir / out_name
                try:
                    meta = process_file(src_path, dst_path)
                    result = {
                        **meta,
                        "original_name": name,
                        "download_name": f"cleaned_{name}",
                        "job_id": job_id,
                        "download_url": reverse("download", args=[out_name]),
                        "view_url": reverse("view_file", args=[out_name]),
                        "extract_url": reverse("extract", args=[out_name]),
                    }
                except Exception as exc:  # noqa: BLE001 - show to user in demo UI
                    error = str(exc)

    return render(
        request,
        "remover/home.html",
        {
            "form": form,
            "result": result,
            "error": error,
        },
    )


def download(request, filename: str):
    return _serve_output(filename, as_attachment=True)


@xframe_options_sameorigin
def view_file(request, filename: str):
    """Open cleaned PDF in the browser (inline), also embeddable in the result page."""
    return _serve_output(filename, as_attachment=False)


@require_http_methods(["POST"])
def extract(request, filename: str):
    """Cut a cleaned PDF into one image per question."""
    safe = Path(filename).name
    src = Path(settings.MEDIA_ROOT) / "outputs" / safe
    if src.suffix.lower() != ".pdf" or not src.is_file():
        raise Http404("File not found")
    job = src.stem
    try:
        extract_questions(src, Path(settings.MEDIA_ROOT) / "extracted" / job)
    except Exception as exc:  # noqa: BLE001 - show to user in demo UI
        return render(
            request, "remover/home.html", {"form": UploadForm(), "error": f"Extraction failed: {exc}"}
        )
    return redirect("extracted", job=job)


def _job(job: str) -> tuple[Path, dict]:
    root = (Path(settings.MEDIA_ROOT) / "extracted").resolve()
    folder = (root / job).resolve()
    path = folder / "questions.json"
    if folder.parent != root or not path.is_file():
        raise Http404("Not found")
    return folder, json.loads(path.read_text(encoding="utf-8"))


def _question_json(data: dict) -> dict:
    sections = [
        {k: s[k] for k in ("type", "content", "as_image", "can_image", "image")}
        for s in data["sections"]
    ]
    return {"sections": sections, "markdown": data["markdown"], "warning": data["warning"]}


def _answer(action) -> JsonResponse:
    try:
        return JsonResponse(_question_json(action()))
    except question_text.ReadError as exc:
        return JsonResponse({"error": str(exc)}, status=400)


@require_http_methods(["GET"])
def extracted(request, job: str):
    folder, data = _job(job)
    done = {}
    for q in data["questions"]:
        saved = question_text.load(folder, q["number"])
        if saved:
            done[q["number"]] = _question_json(saved)
    return render(request, "remover/extracted.html", {"job": job, "data": data, "done": done})


@require_http_methods(["POST"])
def read_text(request, job: str, number: int):
    """Make Markdown for one question (uses Gemini unless already saved)."""
    folder, data = _job(job)
    if number not in {q["number"] for q in data["questions"]}:
        raise Http404("No such question")
    again = request.POST.get("again") == "1"
    return _answer(lambda: question_text.read_question(folder, number, again))


@require_http_methods(["POST"])
def section_image(request, job: str, number: int, index: int):
    """Switch one section between text and an image."""
    folder, _ = _job(job)
    as_image = request.POST.get("image") == "1"
    return _answer(lambda: question_text.set_image(folder, number, index, as_image))


@require_http_methods(["GET"])
def markdown_zip(request, job: str):
    folder, _ = _job(job)
    final = folder / "final"
    files = [p for p in sorted(final.rglob("*")) if p.is_file()]
    if not files:
        raise Http404("Nothing read yet")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(final).as_posix())
    out.seek(0)
    return FileResponse(out, as_attachment=True, filename=f"{folder.name}.zip")


@require_http_methods(["GET"])
def extracted_file(request, job: str, path: str):
    root = (Path(settings.MEDIA_ROOT) / "extracted").resolve()
    target = (root / job / path).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise Http404("File not found")
    return FileResponse(target.open("rb"))
