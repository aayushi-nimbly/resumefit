"""Local web UI: a FastAPI app serving a JSON API and a single static page.

It runs the same pipeline as the CLI (`tailor.prepare` / `tailor.finish`). It is meant for one
person on their own machine: it listens on 127.0.0.1 and keeps prepared tailoring sessions in
memory between "analyse" and "create".
"""

import json
import logging
import shutil
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Annotated, Literal

import httpx
import pymupdf
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from resumefit.config import Settings, get_settings
from resumefit.embedding import embed_pending
from resumefit.experience.validate import validate_data
from resumefit.importer import import_file
from resumefit.jd import JDError, load_jd
from resumefit.library import (
    LibraryEntry,
    ReuseCandidate,
    delete_entry,
    entry_staleness,
    file_hash,
    get_entry,
    list_entries,
)
from resumefit.llm import LLMUnavailableError, get_llm
from resumefit.planner import Confirmed
from resumefit.resume.document import Resume
from resumefit.resume.fonts import fetch_google_font, font_dirs
from resumefit.resume.layout import parse_layout
from resumefit.store import Store
from resumefit.tailor import (
    Prepared,
    TailorError,
    changes_to_edits,
    draft,
    finish,
    fit_problems,
    output_name,
    prepare,
    replan,
)
from resumefit.web.editor import EditorModel, build_editor, font_bytes, page_png

STATIC = Path(__file__).parent / "static"
MAX_SESSIONS = 20
PREVIEW_DPI = 110


class TailorRequest(BaseModel):
    jd: str
    fresh: bool = False
    mode: Literal["realistic", "stretch"] = "realistic"


class ConfirmedSkill(BaseModel):
    name: str
    note: str = ""
    bullet: str | None = None


class ReplanRequest(BaseModel):
    mode: Literal["realistic", "stretch"] = "stretch"
    confirmed: list[ConfirmedSkill] = []


class Change(BaseModel):
    id: str  # bullet or skill row id
    text: str  # the line's final text, with **bold** markup


class ChangesRequest(BaseModel):
    changes: list[Change]


def editable_blocks(resume: Resume) -> list[dict]:
    """Every line you may edit: bullets (with their entry) and skill rows."""
    blocks = []
    for section in resume.layout.sections:
        for skill in section.skills:
            block = skill.as_bullet()
            blocks.append(
                {
                    "id": skill.id,
                    "kind": "skills",
                    "where": f"Skills · {skill.label}",
                    "markup": resume.markup(skill.id),
                    "lines": block.line_count,
                    "editable": not resume.editable_styles(block),
                }
            )
        for entry in section.entries:
            for bullet in entry.bullets:
                blocks.append(
                    {
                        "id": bullet.id,
                        "kind": "bullet",
                        "where": f"{section.title} · {entry.title}",
                        "markup": resume.markup(bullet.id),
                        "lines": bullet.line_count,
                        "editable": not resume.editable_styles(bullet),
                    }
                )
    return blocks


logger = logging.getLogger(__name__)


def _store(settings: Settings) -> Store:
    return Store(settings.db_path)


def _embed_in_background(settings: Settings) -> None:
    with _store(settings) as store:
        try:
            embed_pending(store, get_llm(settings))
        except LLMUnavailableError as exc:
            logger.warning("Embedding paused, model unavailable: %s", exc)


def _bad_request(message: str, status: int = 400) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


def render_png(pdf: Path, highlights: list[tuple[float, float, float, float]] = ()) -> bytes:
    """First page as PNG, with optional translucent highlights (preview only, not the PDF)."""
    doc = pymupdf.open(pdf)
    try:
        page = doc[0]
        for x0, y0, x1, y1 in highlights:
            page.draw_rect(
                pymupdf.Rect(x0 - 2, y0 - 1, x1 + 2, y1 + 1),
                color=None,
                fill=(1.0, 0.85, 0.2),
                fill_opacity=0.35,
                overlay=False,
            )
        return page.get_pixmap(dpi=PREVIEW_DPI, alpha=False).tobytes("png")
    finally:
        doc.close()


def block_boxes(pdf: Path, ids: set[str]) -> list[tuple[float, float, float, float]]:
    """Bounding boxes of bullets / skill rows by id, read from the PDF itself."""
    layout = parse_layout(pdf)
    blocks = layout.bullets + [k.as_bullet() for k in layout.skills]
    return [b.bbox for b in blocks if b.id in ids]


def entry_summary(entry: LibraryEntry, stale: str | None = None) -> dict:
    return {
        "id": entry.id,
        "label": entry.label,
        "role": entry.role,
        "company": entry.company,
        "category": entry.category,
        "seniority": entry.seniority,
        "created_at": entry.created_at,
        "edits": len(entry.edits),
        "stale": stale,
        "pdf_url": f"/api/library/{entry.id}/pdf",
        "preview_url": f"/api/library/{entry.id}/preview.png",
    }


def candidate_json(candidate: ReuseCandidate) -> dict:
    return {
        "entry": entry_summary(candidate.entry, candidate.stale),
        "shown": candidate.shown,
        "missing": [{"name": r.name, "importance": r.importance} for r in candidate.missing],
        "score": round(candidate.score, 3),
        "reusable": candidate.reusable,
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="ResumeFit")
    sessions: OrderedDict[str, Prepared] = OrderedDict()
    dirs = font_dirs(settings.resumefit_home)
    drafts = settings.resumefit_home / "drafts"
    drafts.mkdir(parents=True, exist_ok=True)

    def base_resume() -> Path:
        return settings.base_resume

    # ---------- status ----------

    @app.get("/api/status")
    def status() -> dict:
        llm = get_llm(settings)
        provider = llm.status()
        with _store(settings) as store:
            data = store.experience()
            embeddings = store.embedding_status(llm.embed_model)
            source = store.get_meta("experience_source")
        base = base_resume()
        return {
            "experience": None
            if data is None
            else {
                "owner": data.metadata.owner_name,
                "projects": len(data.projects),
                "pull_requests": len(data.pull_requests),
                "source": source,
            },
            "embeddings": {"embedded": embeddings.embedded, "total": embeddings.total},
            "llm": {
                "provider": settings.llm_provider,
                "model": settings.chat_model,
                "reachable": provider.reachable,
                "missing_models": provider.missing_models,
            },
            "resume": {"exists": base.exists(), "path": str(base)},
        }

    # ---------- base resume ----------

    @app.get("/api/resume")
    def resume_info() -> dict:
        base = base_resume()
        if not base.exists():
            raise _bad_request(f"No base resume at {base}. Upload one first.", 404)
        resume = Resume.open(base, dirs)
        layout = resume.layout
        fonts = []
        for key, match in resume.fonts.matched.items():
            fonts.append(
                {
                    "style": str(key),
                    "source": match.source.name,
                    "location": match.location,
                    "mean_error": round(match.mean_error, 3),
                    "usable": match.usable,
                }
            )
        unmatched = [
            {"style": str(k), "reason": why}
            for k, why in resume.fonts.unmatched.items()
            if k not in resume.fonts.matched
        ]
        sections = []
        for section in layout.sections:
            sections.append(
                {
                    "title": section.title,
                    "skills": [
                        {"id": k.id, "label": k.label, "values": k.values} for k in section.skills
                    ],
                    "entries": [
                        {
                            "title": entry.title,
                            "heading": [r.text for r in entry.heading],
                            "bullets": [
                                {
                                    "id": b.id,
                                    "markup": resume.markup(b.id),
                                    "lines": b.line_count,
                                    "editable": not resume.editable_styles(b),
                                }
                                for b in entry.bullets
                            ],
                        }
                        for entry in section.entries
                    ],
                }
            )
        return {
            "path": str(base),
            "pages": layout.page_count,
            "body_size": layout.body_size,
            "fonts": fonts,
            "unmatched_fonts": unmatched,
            "sections": sections,
        }

    @app.get("/api/resume/preview.png")
    def resume_preview() -> Response:
        base = base_resume()
        if not base.exists():
            raise _bad_request("No base resume yet.", 404)
        return Response(render_png(base), media_type="image/png")

    @app.post("/api/resume")
    async def upload_resume(file: Annotated[UploadFile, File()]) -> dict:
        data = await file.read()
        if not data.startswith(b"%PDF"):
            raise _bad_request("That isn't a PDF file.")
        base = base_resume()
        base.parent.mkdir(parents=True, exist_ok=True)
        incoming = base.with_suffix(".upload.pdf")
        incoming.write_bytes(data)
        try:
            parse_layout(incoming)  # rejects scanned or unreadable PDFs before anything changes
        except Exception as exc:  # pymupdf raises several error types for broken files
            incoming.unlink(missing_ok=True)
            raise _bad_request(f"Couldn't use that PDF: {exc}") from exc
        if base.exists():
            shutil.copyfile(base, base.with_suffix(".previous.pdf"))
        incoming.replace(base)
        return resume_info()

    @app.post("/api/resume/fonts")
    def fetch_fonts() -> dict:
        """Download missing fonts for the base resume from Google Fonts."""
        base = base_resume()
        if not base.exists():
            raise _bad_request("Upload your resume first.", 404)
        missing = {key.family for key in Resume.open(base, dirs).fonts.unmatched}
        fetched, not_found = [], []
        for family in sorted(missing):
            try:
                saved = fetch_google_font(family, settings.resumefit_home / "fonts")
            except httpx.HTTPError as exc:
                raise _bad_request(f"Couldn't reach Google Fonts: {exc}", 503) from exc
            (fetched if saved else not_found).append(family)
        return {"fetched": fetched, "not_found": not_found, "resume": resume_info()}

    # ---------- experience ----------

    @app.post("/api/experience")
    async def upload_experience(
        file: Annotated[UploadFile, File()], background: BackgroundTasks
    ) -> dict:
        try:
            raw = json.loads(await file.read())
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise _bad_request(f"That isn't a JSON file: {exc}") from exc
        validation = validate_data(raw)
        if not validation.is_valid:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "The experience file has errors; nothing was imported.",
                    "errors": [str(i) for i in validation.errors[:25]],
                    "more": max(0, len(validation.errors) - 25),
                },
            )
        target = settings.resumefit_home / "experience.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        with _store(settings) as store:
            result = import_file(store, target, llm=None)
        # Embedding can take a while for a large history; search works by keyword meanwhile.
        background.add_task(_embed_in_background, settings)
        return {
            "projects": result.projects,
            "pull_requests": result.pull_requests,
            "chunks": result.chunks,
            "warnings": len(validation.warnings),
        }

    @app.post("/api/embed")
    def embed(background: BackgroundTasks) -> dict:
        """Resume building the search index (e.g. after the model was started)."""
        background.add_task(_embed_in_background, settings)
        return {"started": True}

    # ---------- tailoring ----------

    def session_json(session_id: str, prepared: Prepared) -> dict:
        with _store(settings) as store:
            names = {p.id: p.name for p in store.require_experience().projects}
        jd, profile = prepared.jd, prepared.profile
        result: dict = {
            "id": session_id,
            "jd": {
                "source": jd.source,
                "title": jd.title,
                "company": jd.company,
                "chars": len(jd.text),
            },
            "profile": None,
            "reuse": None,
            "exact": prepared.decision.exact,
            "considered": [candidate_json(c) for c in prepared.decision.considered[:5]],
            "plan": None,
            "blocks": [],
        }
        if profile is not None:
            result["profile"] = {
                "role": profile.role,
                "category": profile.category.value,
                "seniority": profile.seniority,
                "company": profile.company,
                "requirements": [
                    {
                        "name": r.name,
                        "importance": r.importance,
                        "coverage": r.coverage,
                        "reason": r.reason,
                        "projects": [names.get(p, p) for p in r.evidence_projects],
                    }
                    for r in profile.requirements
                ],
            }
        if prepared.decision.reuse is not None:
            result["reuse"] = candidate_json(prepared.decision.reuse)
        if prepared.resume is not None:
            result["blocks"] = editable_blocks(prepared.resume)
        if prepared.plan is not None:
            plan = prepared.plan
            result["plan"] = {
                "mode": plan.mode,
                "budget": plan.budget,
                "already_shown": plan.already_shown,
                "confirmed": plan.confirmed,
                "why_unplaced": plan.why_unplaced,
                "gaps": [{"name": r.name, "importance": r.importance} for r in plan.gaps],
                "unplaced": plan.unplaced,
                "rejected": [{"id": i, "reason": why} for i, why in plan.rejected],
                "edits": [
                    {
                        "index": i,
                        "id": e.bullet.id,
                        "kind": "skills" if e.bullet.id.startswith("s") else "bullet",
                        "before": e.before,
                        "after": e.after,
                        "requirements": e.requirements,
                        "project": names.get(e.project_id),
                        "evidence": e.evidence,
                        "source": e.source,
                        "replaces": e.replaces,
                    }
                    for i, e in enumerate(plan.edits)
                ],
            }
        return result

    def _session(session_id: str) -> Prepared:
        prepared = sessions.get(session_id)
        if prepared is None:
            raise _bad_request("This session expired. Analyse the job description again.", 404)
        return prepared

    def _model_errors(exc: Exception) -> HTTPException:
        if isinstance(exc, LLMUnavailableError):
            return _bad_request(
                f"The model isn't reachable ({exc}). Start it with `ollama serve`.", 503
            )
        return _bad_request(str(exc))

    @app.post("/api/tailor")
    def tailor(request: TailorRequest) -> dict:
        try:
            jd = load_jd(request.jd.strip())
        except JDError as exc:
            raise _bad_request(str(exc)) from exc
        llm = get_llm(settings)
        with _store(settings) as store:
            try:
                prepared = prepare(
                    store, llm, jd, base_resume(), dirs, fresh=request.fresh, mode=request.mode
                )
            except (TailorError, LookupError, LLMUnavailableError) as exc:
                raise _model_errors(exc) from exc
        session_id = uuid.uuid4().hex[:12]
        sessions[session_id] = prepared
        while len(sessions) > MAX_SESSIONS:
            sessions.popitem(last=False)
        return session_json(session_id, prepared)

    @app.post("/api/tailor/{session_id}/replan")
    def replan_tailor(session_id: str, request: ReplanRequest) -> dict:
        prepared = _session(session_id)
        confirmed = [
            Confirmed(c.name.strip(), c.note.strip(), c.bullet or None)
            for c in request.confirmed
            if c.name.strip()
        ]
        with _store(settings) as store:
            try:
                replan(
                    store,
                    get_llm(settings),
                    prepared,
                    base_resume(),
                    dirs,
                    mode=request.mode,
                    confirmed=confirmed,
                )
            except (TailorError, LookupError, LLMUnavailableError, KeyError) as exc:
                raise _model_errors(exc) from exc
        return session_json(session_id, prepared)

    def _edits(prepared: Prepared, changes: list[Change]):
        try:
            return changes_to_edits(prepared, [(c.id, c.text) for c in changes])
        except KeyError as exc:
            raise _bad_request(exc.args[0]) from exc

    @app.post("/api/tailor/{session_id}/preview")
    def preview_tailor(session_id: str, request: ChangesRequest) -> dict:
        prepared = _session(session_id)
        if prepared.resume is None:
            raise _bad_request("Nothing to preview for this job.")
        edits = _edits(prepared, request.changes)
        problems = fit_problems(prepared, edits)
        if problems:
            return {"problems": problems, "preview_url": None}
        try:
            draft(prepared, edits, drafts / f"{session_id}.pdf")
        except TailorError as exc:
            raise _bad_request(str(exc)) from exc
        boxes = [e.bullet.bbox for e in edits]
        (drafts / f"{session_id}.png").write_bytes(render_png(drafts / f"{session_id}.pdf", boxes))
        return {"problems": {}, "preview_url": f"/api/tailor/{session_id}/draft.png"}

    editors: dict[str, EditorModel] = {}

    def _editor(session_id: str) -> EditorModel:
        prepared = _session(session_id)
        if prepared.resume is None:
            raise _bad_request("Nothing to edit for this job.")
        if session_id not in editors:
            editors[session_id] = build_editor(prepared.resume)
            for stale in [k for k in editors if k not in sessions]:
                editors.pop(stale, None)
        return editors[session_id]

    @app.get("/api/tailor/{session_id}/editor")
    def editor(session_id: str) -> dict:
        return _editor(session_id).to_json(session_id)

    @app.get("/api/tailor/{session_id}/editor/page/{page}.png")
    def editor_page(session_id: str, page: int) -> Response:
        model = _editor(session_id)
        if not 0 <= page < len(model.images):
            raise _bad_request("No such page.", 404)
        return Response(page_png(model, page), media_type="image/png")

    @app.get("/api/tailor/{session_id}/editor/font/{font_id}.ttf")
    def editor_font(session_id: str, font_id: str) -> Response:
        model = _editor(session_id)
        if font_id not in model.fonts:
            raise _bad_request("No such font.", 404)
        return Response(font_bytes(model, font_id), media_type="font/ttf")

    @app.get("/api/tailor/{session_id}/draft.png")
    def draft_png(session_id: str) -> Response:
        path = drafts / f"{session_id}.png"
        if not path.exists():
            raise _bad_request("No preview yet.", 404)
        return Response(path.read_bytes(), media_type="image/png")

    @app.post("/api/tailor/{session_id}/finish")
    def finish_tailor(session_id: str, request: ChangesRequest) -> dict:
        prepared = _session(session_id)
        if prepared.resume is None or prepared.profile is None:
            raise _bad_request("Nothing to create for this job.")
        edits = _edits(prepared, request.changes)
        problems = fit_problems(prepared, edits)
        if problems:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "Some lines no longer fit; shorten them and try again.",
                    "errors": [f"{i}: {why}" for i, why in problems.items()],
                },
            )
        with _store(settings) as store:
            try:
                done = finish(
                    store, prepared, edits, base_resume(), settings.library_dir, Path("out")
                )
            except TailorError as exc:
                raise _bad_request(str(exc)) from exc
        sessions.pop(session_id, None)
        for suffix in (".pdf", ".png"):
            (drafts / f"{session_id}{suffix}").unlink(missing_ok=True)
        return {
            "entry": entry_summary(done.entry),
            "shown_before": done.shown_before,
            "shown_after": done.shown_after,
            "backed": done.backed,
            "output": str(done.output),
        }

    # ---------- library ----------

    def _hashes() -> tuple[str | None, str | None]:
        base = base_resume()
        with _store(settings) as store:
            return (file_hash(base) if base.exists() else None), store.experience_hash()

    @app.get("/api/library")
    def library(category: str | None = None) -> list[dict]:
        base_hash, experience_hash = _hashes()
        with _store(settings) as store:
            entries = list_entries(store, category)
        return [entry_summary(e, entry_staleness(e, base_hash, experience_hash)) for e in entries]

    def _entry(entry_id: str) -> LibraryEntry:
        with _store(settings) as store:
            try:
                return get_entry(store, entry_id)
            except KeyError as exc:
                raise _bad_request(exc.args[0], 404) from exc

    @app.get("/api/library/{entry_id}")
    def library_entry(entry_id: str) -> dict:
        entry = _entry(entry_id)
        base_hash, experience_hash = _hashes()
        return {
            **entry_summary(entry, entry_staleness(entry, base_hash, experience_hash)),
            "jd_source": entry.jd_source,
            "jd_text": entry.jd_text,
            "requirements": [
                {"name": r.name, "importance": r.importance, "coverage": r.coverage}
                for r in entry.profile.requirements
            ],
            "changes": entry.edits,
        }

    @app.get("/api/library/{entry_id}/pdf")
    def library_pdf(entry_id: str) -> FileResponse:
        entry = _entry(entry_id)
        if not entry.pdf_path.exists():
            raise _bad_request("The PDF file is missing.", 404)
        return FileResponse(
            entry.pdf_path, media_type="application/pdf", filename=output_name(entry.profile)
        )

    @app.get("/api/library/{entry_id}/preview.png")
    def library_preview(entry_id: str, highlight: bool = True) -> Response:
        entry = _entry(entry_id)
        if not entry.pdf_path.exists():
            raise _bad_request("The PDF file is missing.", 404)
        boxes = block_boxes(entry.pdf_path, {e["bullet"] for e in entry.edits}) if highlight else []
        return Response(render_png(entry.pdf_path, boxes), media_type="image/png")

    @app.delete("/api/library/{entry_id}")
    def library_delete(entry_id: str) -> dict:
        with _store(settings) as store:
            try:
                entry = delete_entry(store, entry_id)
            except KeyError as exc:
                raise _bad_request(exc.args[0], 404) from exc
        return {"deleted": entry.id}

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
