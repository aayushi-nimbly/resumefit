"""Tailor the base resume to a job description, or reuse one from the library.

`prepare` decides what to do (reuse, or a plan of edits to review); `finish` writes the accepted
edits, verifies the PDF and saves it to the library. The review in between belongs to the caller
(the CLI asks per edit).
"""

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from resumefit.jd import JobDescription
from resumefit.library import (
    LibraryEntry,
    ReuseDecision,
    find_reusable,
    requirement_terms,
    save_entry,
    shows,
)
from resumefit.llm import LLMProvider
from resumefit.planner import Confirmed, Plan, ProposedEdit, plan_edits
from resumefit.requirements import JobProfile, analyse
from resumefit.resume.document import Resume
from resumefit.resume.writer import Edit
from resumefit.store import Store


@dataclass
class Prepared:
    jd: JobDescription
    decision: ReuseDecision
    profile: JobProfile | None = None
    resume: Resume | None = None
    plan: Plan | None = None


@dataclass
class Finished:
    entry: LibraryEntry
    output: Path
    shown_before: list[str] = field(default_factory=list)
    shown_after: list[str] = field(default_factory=list)
    backed: list[str] = field(default_factory=list)


class TailorError(RuntimeError):
    pass


def prepare(
    store: Store,
    llm: LLMProvider,
    jd: JobDescription,
    base_resume: Path,
    font_dirs: list[Path],
    *,
    fresh: bool = False,
    mode: str = "realistic",
) -> Prepared:
    if not base_resume.exists():
        raise TailorError(
            f"Base resume not found at {base_resume}. Copy your resume PDF there, or set "
            "RESUME_PDF in .env."
        )
    store.require_experience()
    if not fresh:
        exact = find_reusable(store, jd, None, base_resume)
        if exact.reuse is not None:
            return Prepared(jd, exact)

    profile = analyse(store, llm, jd.text, jd.company)
    decision = find_reusable(store, jd, profile, base_resume, fresh=fresh)
    if decision.reuse is not None and not fresh:
        return Prepared(jd, decision, profile)

    resume = Resume.open(base_resume, font_dirs)
    plan = plan_edits(store, llm, resume, profile, mode=mode)
    return Prepared(jd, ReuseDecision(None, considered=decision.considered), profile, resume, plan)


def replan(
    store: Store,
    llm: LLMProvider,
    prepared: Prepared,
    base_resume: Path,
    font_dirs: list[Path],
    *,
    mode: str,
    confirmed: list[Confirmed] | None = None,
) -> Prepared:
    """Plan again for the same job (no new JD analysis), e.g. in stretch mode with skills you
    confirmed. Also works on a job that matched a saved resume."""
    if prepared.profile is None:
        prepared.profile = analyse(store, llm, prepared.jd.text, prepared.jd.company)
    if prepared.resume is None:
        prepared.resume = Resume.open(base_resume, font_dirs)
    prepared.plan = plan_edits(
        store, llm, prepared.resume, prepared.profile, mode=mode, confirmed=confirmed
    )
    prepared.decision = ReuseDecision(None, considered=prepared.decision.considered)
    return prepared


def output_name(profile: JobProfile) -> str:
    who = profile.company or profile.role
    return "resume-" + re.sub(r"[^a-z0-9]+", "-", who.lower()).strip("-")[:40] + ".pdf"


def deliver(entry: LibraryEntry, out_dir: Path) -> Path:
    """Copy a library resume to the output folder under a friendly name."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / output_name(entry.profile)
    shutil.copyfile(entry.pdf_path, target)
    return target


def _shown(text: str, profile: JobProfile, store: Store) -> list[str]:
    data = store.require_experience()
    return [
        r.name for r in profile.requirements if r.backed and shows(text, requirement_terms(r, data))
    ]


def finish(
    store: Store,
    prepared: Prepared,
    accepted: list[ProposedEdit],
    base_resume: Path,
    library_dir: Path,
    out_dir: Path,
) -> Finished:
    assert prepared.resume is not None and prepared.profile is not None
    from resumefit.library import pdf_text

    resume, profile = prepared.resume, prepared.profile
    work = library_dir / ".work.pdf"
    if accepted:
        outcome = resume.apply([Edit(e.bullet, e.after) for e in accepted], work)
        if not outcome.verification.ok:
            work.unlink(missing_ok=True)
            raise TailorError(
                "The edited PDF failed verification "
                f"({outcome.verification.changed_pixels_outside} pixels changed outside the "
                f"edits, text check {outcome.verification.text_ok}). Nothing was saved."
            )
    else:
        library_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base_resume, work)

    edits = [
        {
            "bullet": e.bullet.id,
            "before": e.before,
            "after": e.after,
            "requirements": e.requirements,
            "project": e.project_id,
            "source": e.source,
        }
        for e in accepted
    ]
    entry = save_entry(store, library_dir, work, prepared.jd, profile, base_resume, edits)
    work.unlink(missing_ok=True)
    return Finished(
        entry=entry,
        output=deliver(entry, out_dir),
        shown_before=_shown(pdf_text(base_resume), profile, store),
        shown_after=_shown(entry.resume_text, profile, store),
        backed=[r.name for r in profile.requirements if r.backed],
    )


# ---------- your own edits before saving ----------


def changes_to_edits(prepared: Prepared, changes: list[tuple[str, str]]) -> list[ProposedEdit]:
    """Turn the final text of each changed line (by bullet / skill row id) into edits.

    A line keeps what the plan said about it (requirements, evidence); if you changed the
    wording, or edited a line the plan didn't touch, it is marked as edited by you.
    """
    assert prepared.resume is not None
    planned = {e.bullet.id: e for e in (prepared.plan.edits if prepared.plan else [])}
    edits = []
    for block_id, text in changes:
        text = text.strip()
        block = prepared.resume.bullet(block_id)
        before = prepared.resume.markup(block_id)
        if not text or text == before:
            continue
        plan = planned.get(block_id)
        if plan is not None and plan.after == text:
            edits.append(plan)
        elif plan is not None:
            edits.append(
                ProposedEdit(
                    block,
                    before,
                    text,
                    plan.requirements,
                    plan.project_id,
                    plan.evidence,
                    "edited",
                )
            )
        else:
            edits.append(ProposedEdit(block, before, text, [], "", ["Edited by you"], "edited"))
    return edits


def fit_problems(prepared: Prepared, edits: list[ProposedEdit]) -> dict[str, str]:
    """Edits that would not fit their lines in the PDF: bullet id -> why."""
    assert prepared.resume is not None
    problems = {}
    for edit in edits:
        why = prepared.resume.check(Edit(edit.bullet, edit.after))
        if why is not None:
            problems[edit.bullet.id] = why
    return problems


def draft(prepared: Prepared, edits: list[ProposedEdit], out: Path) -> Path:
    """Write a preview PDF with these edits (not saved to the library)."""
    assert prepared.resume is not None
    if edits:
        outcome = prepared.resume.apply([Edit(e.bullet, e.after) for e in edits], out)
        if not outcome.verification.ok:
            raise TailorError("The preview failed verification; try different wording.")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(prepared.resume.layout.path, out)
    return out
