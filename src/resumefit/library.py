"""The library of generated resumes, grouped by role category, and reuse of existing ones.

Before a new resume is generated for a JD, the library is checked:

1. the same JD (same fingerprint) -> its resume is returned as is;
2. otherwise, resumes of the same category are scored by code: of the new JD's requirements
   that the engineer's experience backs, how many does that tailored resume already show?
   A resume is reused when it shows at least `REUSE_THRESHOLD` of them and no backed *required*
   one is missing.

A resume is never reused when the base resume or the experience data changed after it was
made: it would be built from outdated material.
"""

import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pymupdf

from resumefit.experience.lookup import short_forms
from resumefit.experience.models import ExperienceFile
from resumefit.jd import JobDescription
from resumefit.requirements import JobProfile, Requirement
from resumefit.store import Store
from resumefit.vocabulary import normalise, targets_for, terms_in

REUSE_THRESHOLD = 0.85


@dataclass
class LibraryEntry:
    id: str
    created_at: str
    category: str
    role: str
    company: str | None
    seniority: str | None
    jd_fingerprint: str
    jd_source: str
    jd_text: str
    profile: JobProfile
    base_resume_hash: str
    experience_hash: str
    pdf_path: Path
    edits: list[dict]
    resume_text: str

    @property
    def label(self) -> str:
        at = f" at {self.company}" if self.company else ""
        return f"{self.role}{at} ({self.created_at[:10]})"


@dataclass
class ReuseCandidate:
    entry: LibraryEntry
    shown: list[str]  # backed requirements the resume already shows
    missing: list[Requirement]  # backed requirements it does not show
    score: float
    stale: str | None = None  # why it can't be reused even if it matches

    @property
    def missing_required(self) -> list[Requirement]:
        return [r for r in self.missing if r.importance == "required"]

    @property
    def reusable(self) -> bool:
        return self.stale is None and self.score >= REUSE_THRESHOLD and not self.missing_required


@dataclass
class ReuseDecision:
    reuse: ReuseCandidate | None
    exact: bool = False  # the very same JD was tailored before
    considered: list[ReuseCandidate] = field(default_factory=list)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def pdf_text(path: Path) -> str:
    doc = pymupdf.open(path)
    try:
        return "\n".join(page.get_text() for page in doc)
    finally:
        doc.close()


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:30]


# ---------- storage ----------


def _row_to_entry(row) -> LibraryEntry:
    return LibraryEntry(
        id=row["id"],
        created_at=row["created_at"],
        category=row["category"],
        role=row["role"],
        company=row["company"],
        seniority=row["seniority"],
        jd_fingerprint=row["jd_fingerprint"],
        jd_source=row["jd_source"],
        jd_text=row["jd_text"],
        profile=JobProfile.from_dict(json.loads(row["profile"])),
        base_resume_hash=row["base_resume_hash"],
        experience_hash=row["experience_hash"],
        pdf_path=Path(row["pdf_path"]),
        edits=json.loads(row["edits"]),
        resume_text=row["resume_text"],
    )


def list_entries(store: Store, category: str | None = None) -> list[LibraryEntry]:
    sql, params = "SELECT * FROM resumes", ()
    if category:
        sql, params = sql + " WHERE lower(category) = lower(?)", (category,)
    rows = store.conn.execute(sql + " ORDER BY created_at DESC", params).fetchall()
    return [_row_to_entry(r) for r in rows]


def get_entry(store: Store, entry_id: str) -> LibraryEntry:
    row = store.conn.execute("SELECT * FROM resumes WHERE id = ?", (entry_id,)).fetchone()
    if row is None:
        # Allow a unique prefix, so long ids don't have to be typed in full.
        rows = store.conn.execute(
            "SELECT * FROM resumes WHERE id LIKE ? || '%'", (entry_id,)
        ).fetchall()
        if len(rows) != 1:
            raise KeyError(f"no resume '{entry_id}' in the library (see `resumefit library list`)")
        row = rows[0]
    return _row_to_entry(row)


def save_entry(
    store: Store,
    library_dir: Path,
    pdf: Path,
    jd: JobDescription,
    profile: JobProfile,
    base_resume: Path,
    edits: list[dict],
) -> LibraryEntry:
    """Copy `pdf` into the library and record what it was made for."""
    created = datetime.now(UTC)
    who = profile.company or "role"
    entry_id = f"{created:%Y%m%d}-{_slug(profile.category.value)}-{_slug(who)}-{jd.fingerprint[:6]}"
    library_dir.mkdir(parents=True, exist_ok=True)
    target = library_dir / f"{entry_id}.pdf"
    shutil.copyfile(pdf, target)
    experience_hash = store.experience_hash()
    if experience_hash is None:
        raise LookupError("No experience imported yet. Run `resumefit import <file>` first.")
    entry = LibraryEntry(
        id=entry_id,
        created_at=created.isoformat(timespec="seconds"),
        category=profile.category.value,
        role=profile.role,
        company=profile.company,
        seniority=profile.seniority,
        jd_fingerprint=jd.fingerprint,
        jd_source=jd.source,
        jd_text=jd.text,
        profile=profile,
        base_resume_hash=file_hash(base_resume),
        experience_hash=experience_hash,
        pdf_path=target,
        edits=edits,
        resume_text=pdf_text(target),
    )
    store.conn.execute(
        "INSERT OR REPLACE INTO resumes (id, created_at, category, role, company, seniority, "
        "jd_fingerprint, jd_source, jd_text, profile, base_resume_hash, experience_hash, "
        "pdf_path, edits, resume_text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            entry.id,
            entry.created_at,
            entry.category,
            entry.role,
            entry.company,
            entry.seniority,
            entry.jd_fingerprint,
            entry.jd_source,
            entry.jd_text,
            json.dumps(profile.to_dict()),
            entry.base_resume_hash,
            entry.experience_hash,
            str(entry.pdf_path),
            json.dumps(edits),
            entry.resume_text,
        ),
    )
    store.conn.commit()
    return entry


def delete_entry(store: Store, entry_id: str) -> LibraryEntry:
    entry = get_entry(store, entry_id)
    store.conn.execute("DELETE FROM resumes WHERE id = ?", (entry.id,))
    store.conn.commit()
    entry.pdf_path.unlink(missing_ok=True)
    return entry


# ---------- reuse ----------


def requirement_terms(requirement: Requirement, data: ExperienceFile) -> set[str]:
    """Words that show a requirement on a resume: its name, the matching skill with its aliases
    and short forms, skills a JD term maps to ("message queues" -> "Pub/Sub"), and the JD term
    itself ("LLM features" -> "LLM")."""
    terms = {requirement.name, normalise(requirement.name)}
    by_name = {s.name.casefold(): s for s in data.skills}
    for skill in data.skills:
        for alias in skill.aliases:
            by_name.setdefault(alias.casefold(), skill)
    names = set()
    skill = by_name.get(requirement.name.casefold()) or by_name.get(normalise(requirement.name))
    if skill is not None:
        names.add(skill.name)
    for target in targets_for(requirement.name):
        kind, _, value = target.partition(":")
        if kind == "skill":
            names.add(value)
        elif kind == "skill-prefix":
            terms.add(value)
            names |= {s.name for s in data.skills if s.name.startswith(value)}
    for term in terms_in(requirement.name):
        terms.add(term)
    for name in names:
        terms.add(name)
        terms |= short_forms(name)
        if name.casefold() in by_name:
            terms |= set(by_name[name.casefold()].aliases)
    # Singular forms: "queues" is shown by "queue-based".
    terms |= {t[:-1] for t in terms if t.endswith("s") and len(t) > 4}
    return {t for t in terms if len(t.strip()) >= 2}


def shows(text: str, terms: set[str]) -> bool:
    lowered = text.lower()
    return any(re.search(rf"(?<![\w]){re.escape(term.lower())}(?![\w])", lowered) for term in terms)


def score_entry(entry: LibraryEntry, profile: JobProfile, data: ExperienceFile) -> ReuseCandidate:
    backed = [r for r in profile.requirements if r.backed]
    shown, missing = [], []
    for requirement in backed:
        if shows(entry.resume_text, requirement_terms(requirement, data)):
            shown.append(requirement.name)
        else:
            missing.append(requirement)
    score = len(shown) / len(backed) if backed else 0.0
    return ReuseCandidate(entry, shown, missing, score)


def entry_staleness(
    entry: LibraryEntry, base_hash: str | None, experience_hash: str | None
) -> str | None:
    """Why a saved resume is outdated (and so never reused), or None."""
    if not entry.pdf_path.exists():
        return "its PDF is missing"
    if entry.base_resume_hash != base_hash:
        return "your base resume changed since it was made"
    if entry.experience_hash != experience_hash:
        return "your experience data changed since it was made"
    return None


def find_reusable(
    store: Store,
    jd: JobDescription,
    profile: JobProfile | None,
    base_resume: Path,
    *,
    fresh: bool = False,
) -> ReuseDecision:
    """The best resume in the library for this JD, if one is good enough.

    `profile` may be None to only check for the exact same JD (no model call needed).
    """
    data = store.require_experience()
    base_hash, experience_hash = file_hash(base_resume), store.experience_hash()

    def staleness(entry: LibraryEntry) -> str | None:
        return entry_staleness(entry, base_hash, experience_hash)

    entries = list_entries(store)
    if fresh:
        # A fresh resume for this JD replaces its old one; don't weigh the old one.
        entries = [e for e in entries if e.jd_fingerprint != jd.fingerprint]
    for entry in entries:
        if entry.jd_fingerprint == jd.fingerprint and staleness(entry) is None:
            candidate = ReuseCandidate(entry, [], [], 1.0)
            return ReuseDecision(reuse=candidate, exact=True, considered=[candidate])
    if profile is None:
        return ReuseDecision(reuse=None)

    considered = []
    for entry in entries:
        if entry.category != profile.category.value:
            continue
        candidate = score_entry(entry, profile, data)
        candidate.stale = staleness(entry)
        considered.append(candidate)
    considered.sort(
        key=lambda c: (c.reusable, c.score, -len(c.missing_required), c.entry.created_at),
        reverse=True,
    )
    best = considered[0] if considered and considered[0].reusable else None
    return ReuseDecision(reuse=best, considered=considered)
