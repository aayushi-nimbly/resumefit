"""Plan a small set of bullet rewrites that show a JD's requirements, backed by evidence.

1. Targets: requirements the experience backs (strong first, required before nice-to-have) that
   the resume doesn't show yet.
2. Host bullet: each bullet is linked to the project it describes (by searching the experience
   with the bullet's text). A requirement goes to an unedited bullet about one of its evidence
   projects, so the rewrite stays about the same work.
3. Rewrite: the model rewrites that one bullet to show the requirement, using only the
   bullet's own facts and the evidence given.
4. Checks, by code: no new numbers, no newly claimed skill without hands-on evidence, mostly
   words from the bullet or its evidence, and it must fit the same lines in the PDF. A rewrite
   that doesn't fit gets one retry with how much to cut; anything else is dropped.
5. Budget: at most `MAX_EDIT_SHARE` of the bullets change, so the resume stays recognisably
   the same.
"""

import calendar
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date

from resumefit.experience.lookup import NOT_USED, short_forms
from resumefit.experience.models import ExperienceFile
from resumefit.library import requirement_terms, shows
from resumefit.llm import LLMProvider
from resumefit.requirements import Coverage, JobProfile, Requirement, chat_json
from resumefit.resume.document import Resume
from resumefit.resume.layout import Bullet, Entry, SkillLine
from resumefit.resume.markup import plain
from resumefit.resume.writer import Edit
from resumefit.retrieval import SearchFilters, search
from resumefit.store import Store
from resumefit.vocabulary import normalise

MAX_EDIT_SHARE = 0.3
STRETCH_EDIT_SHARE = 0.5  # stretch mode may reword more of the resume
MAX_SKILL_ROW_EDITS = 2
MIN_KNOWN_WORDS = 0.75  # share of a rewrite's words found in the bullet or its evidence
MIN_KEPT_WORDS = 0.6  # share of the original bullet's key words a rewrite must keep
EVIDENCE_CHUNKS = 4
FIT_RETRIES = 2

STOP = set(
    "a an the and or of to in on for with by from at as is are was were be been this that these "
    "those it its into across over via using used use while so than then also their our".split()
)


@dataclass
class ProposedEdit:
    bullet: Bullet
    before: str
    after: str
    requirements: list[str]
    project_id: str
    evidence: list[str]  # chunk titles, for the review screen
    source: str = "evidence"  # "evidence" (backed by data) | "confirmed" (you said you have it)


@dataclass
class Plan:
    edits: list[ProposedEdit] = field(default_factory=list)
    already_shown: list[str] = field(default_factory=list)  # backed and already on the resume
    gaps: list[Requirement] = field(default_factory=list)  # no evidence: never added
    unplaced: list[str] = field(default_factory=list)  # backed, but no bullet to host it
    rejected: list[tuple[str, str]] = field(default_factory=list)  # (bullet id, why)
    budget: int = 0
    mode: str = "realistic"
    confirmed: list[str] = field(default_factory=list)  # skills you confirmed (stretch mode)
    why_unplaced: dict[str, str] = field(default_factory=dict)  # requirement -> why not added


# ---------- bullets and their projects ----------


MONTHS = {
    m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), start=1)
}
_DATE = r"(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?((?:19|20)\d\d)"
DATE_RANGE = re.compile(
    rf"{_DATE}\s*[–—-]\s*(?:{_DATE}|(present|current|now|today))", re.IGNORECASE
)
MAPPING_MIN_HITS = 2  # of the top search hits, at least this many from the same project
MAPPING_MIN_SIMILARITY = 0.65


def entry_dates(entry: Entry) -> tuple[date, date] | None:
    """The date range in an entry's heading ("Jul 2022 – Jul 2023", "2023 – Present")."""
    match = DATE_RANGE.search(" ".join(r.text for r in entry.heading))
    if match is None:
        return None
    m1, y1, m2, y2, open_end = match.groups()
    start = date(int(y1), MONTHS.get((m1 or "jan")[:3].lower(), 1), 1)
    if open_end:
        end = date.today()
    else:
        month = MONTHS.get((m2 or "dec")[:3].lower(), 12)
        end = date(int(y2), month, calendar.monthrange(int(y2), month)[1])
    return start, end


def project_dates(data: ExperienceFile) -> dict[str, tuple[date, date] | None]:
    prs = {pr.id: pr for pr in data.pull_requests}
    spans: dict[str, tuple[date, date] | None] = {}
    for project in data.projects:
        days = [
            d
            for pid in project.pr_ids
            if pid in prs
            for d in (prs[pid].created_at, prs[pid].merged_at)
            if d is not None
        ]
        spans[project.id] = (min(days), max(days)) if days else None
    return spans


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def candidate_projects(entry: Entry, data: ExperienceFile, spans) -> list[str]:
    """Projects a bullet under `entry` may be about.

    A dated entry (a job) only allows projects whose work falls inside its dates. An undated
    entry (a side project) only allows a project with the same name.
    """
    dates = entry_dates(entry)
    if dates is not None:
        start, end = dates
        return [
            pid
            for pid, span in spans.items()
            if span is not None and span[0] <= end and span[1] >= start
        ]
    title = _squash(re.split(r"[|,(–—]", entry.title)[0])
    if len(title) < 3:
        return []
    return [p.id for p in data.projects if title in _squash(p.name) or title in _squash(p.id)]


def bullet_projects(store: Store, llm: LLMProvider, resume: Resume) -> dict[str, str]:
    """Bullet id -> the project it describes, only when that is clear.

    Bullets about work that isn't in the experience data (an older job, a project never
    imported) stay unmapped, so they are never rewritten with another project's evidence.
    """
    data = store.require_experience()
    spans = project_dates(data)
    mapping = {}
    for section in resume.layout.sections:
        for entry in section.entries:
            allowed = candidate_projects(entry, data, spans)
            if not allowed:
                continue
            for bullet in entry.bullets:
                result = search(
                    store, llm, bullet.text, filters=SearchFilters(project_ids=allowed), limit=6
                )
                hits = [h for h in result.hits if h.chunk.project_id]
                if not hits:
                    continue
                top, count = Counter(h.chunk.project_id for h in hits).most_common(1)[0]
                similarity = max((h.vector_score or 0.0) for h in hits if h.chunk.project_id == top)
                if count >= MAPPING_MIN_HITS and similarity >= MAPPING_MIN_SIMILARITY:
                    mapping[bullet.id] = top
    return mapping


def evidence_for(
    store: Store, llm: LLMProvider, requirement: str, project_id: str
) -> list[tuple[str, str]]:
    """(title, text) of the project's chunks most relevant to the requirement."""
    result = search(
        store,
        llm,
        requirement,
        filters=SearchFilters(project_ids=[project_id]),
        limit=EVIDENCE_CHUNKS,
    )
    return [(h.chunk.title, h.chunk.content) for h in result.hits]


# ---------- checks ----------


def _numbers(text: str) -> set[str]:
    return {n.rstrip(".,") for n in re.findall(r"\d[\d.,]*", text)}


def _content_words(text: str) -> list[str]:
    return [
        w
        for w in re.findall(r"[a-z0-9][a-z0-9+#./-]*", text.lower())
        if w not in STOP and len(w) > 2
    ]


def _stem(word: str) -> str:
    return re.sub(r"(ing|ed|es|s)$", "", word)


def honesty_problems(
    before: str,
    after: str,
    evidence: str,
    data: ExperienceFile,
    project_id: str,
    allowed: frozenset[str] = frozenset(),
) -> list[str]:
    """Why a rewrite claims more than the bullet and its evidence support (empty if fine)."""
    problems = []
    before_plain, after_plain = plain(before), plain(after)

    invented = _numbers(after_plain) - _numbers(before_plain) - _numbers(evidence)
    if invented:
        problems.append(f"numbers not in the bullet or evidence: {', '.join(sorted(invented))}")
    dropped = _numbers(before_plain) - _numbers(after_plain)
    if dropped:
        problems.append(f"it dropped the original numbers: {', '.join(sorted(dropped))}")

    original = {_stem(w) for w in _content_words(before_plain)}
    kept = original & {_stem(w) for w in _content_words(after_plain)}
    if original and len(kept) / len(original) < MIN_KEPT_WORDS:
        problems.append(
            f"it kept only {len(kept)} of {len(original)} key words of the original; keep the "
            "original achievement and only reword part of it"
        )

    project = next((p for p in data.projects if p.id == project_id), None)
    used = (
        {link.name for link in project.skills if link.involvement.value not in NOT_USED}
        if project
        else set()
    )
    for skill in data.skills:
        names = [skill.name, *skill.aliases]
        if shows(after_plain, set(names)) and not shows(before_plain, set(names)):
            if skill.name not in used and not any(n.casefold() in allowed for n in names):
                problems.append(f"claims {skill.name}, not used hands-on in this project")

    known = {_stem(w) for w in _content_words(before_plain + " " + evidence)}
    words = _content_words(after_plain)
    if words:
        share = sum(_stem(w) in known for w in words) / len(words)
        if share < MIN_KNOWN_WORDS:
            unknown = sorted({w for w in words if _stem(w) not in known})[:6]
            problems.append(
                f"too much new wording not found in the evidence ({', '.join(unknown)})"
            )
    return problems


# ---------- rewriting ----------

REWRITE_PROMPT = """\
You edit one resume bullet so it shows a skill the job asks for. Rules:
- Keep the original achievement, its numbers and most of its wording; change only what is \
needed to show the skill (often a few words).
- Use ONLY facts from the bullet and the evidence.
- Never invent numbers, tools, team sizes or results.
- Use the job's wording for the skill where the evidence supports it.
- Keep it about the same length as the original: at most {max_chars} characters of plain text.
- Keep the style: starts with a past-tense verb, no period at the end.
- Mark the 1-3 most important phrases in bold with **double asterisks**, like the original.
Return JSON: {{"text": "<the new bullet>"}}"""

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
}


def rewrite(
    llm: LLMProvider,
    before: str,
    requirements: list[str],
    evidence: list[tuple[str, str]],
    max_chars: int,
    feedback: str | None = None,
) -> str:
    evidence_text = "\n\n".join(f"[{title}]\n{text}" for title, text in evidence)
    user = (
        f"Job asks for: {', '.join(requirements)}\n\n"
        f"Original bullet:\n{before}\n\n"
        f"Evidence from my work:\n{evidence_text}"
    )
    if feedback:
        user += f"\n\nYour previous attempt was rejected: {feedback}. Try again."
    data = chat_json(llm, REWRITE_PROMPT.format(max_chars=max_chars), user, REWRITE_SCHEMA)
    text = str(data.get("text", "")).strip().strip('"').rstrip(".")
    return re.sub(r"^[•\-*]\s+", "", text)


# ---------- skills rows ----------

_GENERIC = {"and", "&", "apis", "tools", "other"}


def _label_words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", text.lower())} - _GENERIC


def best_row(skill: str, rows: list[SkillLine], data: ExperienceFile) -> SkillLine | None:
    """The skills row a skill belongs in: rows already holding skills of its category (in the
    experience data), or labelled like it. None when no row fits; it is never forced in."""
    category_of = {s.name.casefold(): s.category for s in data.skills}
    for s in data.skills:
        for form in [*s.aliases, *short_forms(s.name)]:
            category_of.setdefault(form.casefold(), s.category)
    category = category_of.get(skill.casefold())
    if category is None:
        return None
    best, best_score = None, 0
    for row in rows:
        same = sum(category_of.get(v.casefold()) == category for v in row.values)
        score = same + (2 if _label_words(category) & _label_words(row.label) else 0)
        if score > best_score:
            best, best_score = row, score
    return best


def hands_on_skill(requirement: Requirement, data: ExperienceFile) -> tuple[str, list[str]] | None:
    """(canonical skill name, projects using it) when the requirement is a skill used for real."""
    index = {s.name.casefold(): s.name for s in data.skills}
    for skill in data.skills:
        for alias in skill.aliases:
            index.setdefault(alias.casefold(), skill.name)
    name = index.get(requirement.name.casefold())
    if name is None:
        return None
    projects = [
        p.name
        for p in data.projects
        for link in p.skills
        if link.name == name and link.involvement.value not in NOT_USED
    ]
    return (name, projects) if projects else None


def _row_edit(
    resume: Resume,
    row: SkillLine,
    values: list[str],
    label: str,
    asked: list[set[str]],
) -> list[str] | None:
    """The row's values with `label` added: appended, or swapped for the last item this JD
    doesn't ask for when there is no room. None when neither fits the row's lines."""
    if any(v.casefold() == label.casefold() for v in values):
        return None
    options = [values + [label]]
    for i in range(len(values) - 1, -1, -1):
        if not any(shows(values[i], terms) for terms in asked):
            options.append(values[:i] + values[i + 1 :] + [label])
            break
    block = row.as_bullet()
    for option in options:
        if resume.check(Edit(block, ", ".join(option))) is None:
            return option
    return None


def _skill_row_edits(
    resume: Resume,
    profile: JobProfile,
    requirements: list[Requirement],
    data: ExperienceFile,
    changed: dict[str, list[str]],
) -> tuple[list[ProposedEdit], list[str]]:
    """Add skills the JD asks for (and the engineer used) to fitting skills rows."""
    rows = {k.id: k for k in resume.layout.skills}
    if not rows:
        return [], [r.name for r in requirements]
    asked = [requirement_terms(r, data) for r in profile.requirements]
    edits: list[ProposedEdit] = []
    unplaced: list[str] = []
    for requirement in requirements:
        skill = hands_on_skill(requirement, data)
        if skill is None or len(edits) >= MAX_SKILL_ROW_EDITS:
            unplaced.append(requirement.name)
            continue
        name, projects = skill
        label = requirement.name if requirement.name.casefold() != name.casefold() else name
        row = best_row(name, list(rows.values()), data) or _kind_row(name, list(rows.values()))
        if row is None or row.id in changed or resume.editable_styles(row.as_bullet()):
            unplaced.append(requirement.name)
            continue
        values = _row_edit(resume, row, row.values, label, asked)
        if values is None:
            unplaced.append(requirement.name)
            continue
        why = f"{name}: used in {len(projects)} project(s), e.g. {projects[0]}"
        edits.append(
            ProposedEdit(
                row.as_bullet(),
                ", ".join(row.values),
                ", ".join(values),
                [requirement.name],
                "skills",
                [why],
            )
        )
        changed[row.id] = values
    return edits, unplaced


# ---------- stretch mode: skills you confirm you have ----------


@dataclass
class Confirmed:
    """A skill the JD asks for that you say you have, though your data doesn't show it."""

    name: str
    note: str = ""  # where you used it, in your words
    bullet_id: str | None = None  # a bullet to mention it in (optional)


# Which kind of skills row a skill belongs in, when the experience data doesn't say: the kind's
# words are matched against row labels ("Cloud & DevOps", "Frontend", "Databases", ...).
SKILL_KINDS: list[tuple[set[str], set[str]]] = [
    (
        {"cloud", "devops", "infrastructure", "infra", "platform", "ops", "deployment"},
        {
            "kubernetes",
            "k8s",
            "helm",
            "terraform",
            "docker",
            "aws",
            "gcp",
            "azure",
            "ci/cd",
            "jenkins",
            "ansible",
            "serverless",
            "lambda",
            "openshift",
            "argo cd",
            "pulumi",
            "linux",
            "nginx",
            "prometheus",
            "grafana",
            "datadog",
            "github actions",
            "gitlab ci",
        },
    ),
    (
        {"frontend", "front-end", "web", "ui", "client"},
        {
            "react",
            "redux",
            "vue",
            "angular",
            "next.js",
            "nextjs",
            "svelte",
            "html",
            "css",
            "tailwind",
            "webpack",
            "vite",
            "jquery",
            "react native",
        },
    ),
    (
        {"database", "databases", "data", "storage", "db"},
        {
            "postgresql",
            "postgres",
            "mysql",
            "mongodb",
            "redis",
            "sql",
            "nosql",
            "dynamodb",
            "cassandra",
            "elasticsearch",
            "opensearch",
            "sqlite",
            "oracle",
            "snowflake",
            "bigquery",
            "kafka",
        },
    ),
    (
        {"backend", "back-end", "api", "apis", "framework", "frameworks", "server"},
        {
            "graphql",
            "grpc",
            "rest",
            "django",
            "flask",
            "fastapi",
            "express",
            "spring",
            "spring boot",
            "node.js",
            "nestjs",
            "rails",
            "laravel",
            ".net",
            "microservices",
            "rabbitmq",
            "celery",
        },
    ),
    (
        {"language", "languages", "programming"},
        {
            "python",
            "java",
            "go",
            "golang",
            "rust",
            "c++",
            "c#",
            "typescript",
            "javascript",
            "kotlin",
            "swift",
            "ruby",
            "php",
            "scala",
        },
    ),
    (
        {
            "tool",
            "tools",
            "practice",
            "practices",
            "concept",
            "concepts",
            "methodologies",
            "other",
            "engineering",
        },
        {
            "git",
            "code review",
            "code reviews",
            "oop",
            "object-oriented programming",
            "design patterns",
            "agile",
            "scrum",
            "tdd",
            "unit testing",
            "data structures",
            "algorithms",
            "system design",
            "jira",
            "postman",
            "solid",
        },
    ),
]

ROW_PROMPT = """\
A resume's skills section has the rows below (id: label: items). Choose the row where the \
skill fits best, based on the label and the items already in it. Answer "none" only when the \
skill clearly does not belong in any row. Return JSON: {"row": "<one of the ids, or none>"}"""


_LEAD_IN = re.compile(
    r"^(?:(?:strong|solid|good|deep|hands-on|working|proven)\s+)?"
    r"(?:(?:experience|knowledge|familiarity|proficiency|understanding|expertise)"
    r"\s+(?:doing|with|in|of|using)?\s*)?",
    re.IGNORECASE,
)


def skill_label(name: str) -> str:
    """How a JD requirement reads in a skills row: "experience doing code reviews" ->
    "Code Reviews". Names with capitals ("OOP", "PostgreSQL") are kept as they are."""
    label = _LEAD_IN.sub("", name.strip()).strip() or name.strip()
    if label == label.lower():
        label = " ".join(w if len(w) <= 2 else w.capitalize() for w in label.split())
    return label


def _kind_row(name: str, rows: list[SkillLine]) -> SkillLine | None:
    key = name.casefold().strip()
    for kind_words, skills in SKILL_KINDS:
        if key in skills or normalise(key) in skills:
            for row in rows:
                if _label_words(row.label) & {w.rstrip("s") for w in kind_words}:
                    return row
    return None


def _row_for(
    llm: LLMProvider, name: str, rows: list[SkillLine], data: ExperienceFile
) -> SkillLine | None:
    """Your data's category first, then known kinds of skills, then the model."""
    row = best_row(name, rows, data) or _kind_row(name, rows)
    if row is not None:
        return row
    listing = "\n".join(f"{k.id}: {k.label}: {', '.join(k.values)}" for k in rows)
    schema = {
        "type": "object",
        "properties": {"row": {"type": "string", "enum": [k.id for k in rows] + ["none"]}},
        "required": ["row"],
    }
    answer = chat_json(llm, ROW_PROMPT, f"Rows:\n{listing}\n\nSkill: {name}", schema)
    return next((k for k in rows if k.id == str(answer.get("row", "")).strip()), None)


def _confirmed_edits(
    llm: LLMProvider,
    resume: Resume,
    profile: JobProfile,
    confirmed: list[Confirmed],
    data: ExperienceFile,
    plan: Plan,
    changed: dict[str, list[str]],
    projects_of: dict[str, str],
) -> None:
    rows = resume.layout.skills
    asked = [requirement_terms(r, data) for r in profile.requirements]
    taken = {e.bullet.id for e in plan.edits}
    for item in confirmed:
        placed = False
        # 1. In a bullet you chose, using your own note as the evidence.
        if item.bullet_id and item.bullet_id not in taken:
            bullet = resume.bullet(item.bullet_id)
            before = resume.markup(bullet.id)
            evidence = [("Your note", item.note or f"I used {item.name} in this work.")]
            evidence_text = evidence[0][1]
            allowed = frozenset({item.name.casefold()})
            feedback = None
            for _ in range(FIT_RETRIES + 1):
                after = rewrite(
                    llm, before, [item.name], evidence, int(len(plain(before)) * 1.05), feedback
                )
                feedback = _problem(
                    resume,
                    bullet,
                    before,
                    after,
                    evidence_text,
                    data,
                    projects_of.get(bullet.id, ""),
                    {item.name},
                    allowed,
                )
                if feedback is None:
                    plan.edits.append(
                        ProposedEdit(
                            bullet,
                            before,
                            after,
                            [item.name],
                            projects_of.get(bullet.id, ""),
                            ["Confirmed by you"],
                            "confirmed",
                        )
                    )
                    taken.add(bullet.id)
                    placed = True
                    break
            else:
                plan.rejected.append((bullet.id, f"{item.name}: {feedback}"))
        # 2. In the skills row of its kind.
        label = skill_label(item.name)
        row = _row_for(llm, label, rows, data) if rows else None
        if row is None:
            plan.why_unplaced[item.name] = "no skills row of this kind; add it yourself below"
        elif resume.editable_styles(row.as_bullet()):
            plan.why_unplaced[item.name] = f"the {row.label} row's font can't be edited"
        else:
            current = changed.get(row.id, row.values)
            values = _row_edit(resume, row, current, label, asked)
            if values is None:
                plan.why_unplaced[item.name] = f"no room in the {row.label} row"
            else:
                existing = next((e for e in plan.edits if e.bullet.id == row.id), None)
                if existing is not None:
                    existing.after = ", ".join(values)
                    existing.requirements.append(item.name)
                    existing.source = "confirmed"
                else:
                    plan.edits.append(
                        ProposedEdit(
                            row.as_bullet(),
                            ", ".join(row.values),
                            ", ".join(values),
                            [item.name],
                            "skills",
                            ["Confirmed by you"],
                            "confirmed",
                        )
                    )
                changed[row.id] = values
                placed = True
        if placed:
            plan.confirmed.append(item.name)
            plan.why_unplaced.pop(item.name, None)
        else:
            plan.unplaced.append(item.name)


# ---------- planning ----------


def _problem(
    resume: Resume,
    bullet: Bullet,
    before: str,
    after: str,
    evidence: str,
    data: ExperienceFile,
    project_id: str,
    terms: set[str],
    allowed: frozenset[str] = frozenset(),
) -> str | None:
    """Why a rewrite can't be used (fed back to the model), or None."""
    if not after:
        return "it was empty"
    problems = honesty_problems(before, after, evidence, data, project_id, allowed)
    if problems:
        return "; ".join(problems)
    if not shows(after, terms):
        return "it does not mention the skill the job asks for"
    fit = resume.check(Edit(bullet, after))
    if fit is not None and "shorten" in fit:
        over = len(plain(after)) - len(plain(before))
        return f"{fit} (about {max(over, 5)} characters too long)"
    return fit


def _priority(requirement: Requirement) -> tuple:
    return (
        requirement.importance != "required",
        requirement.coverage != Coverage.strong.value,
    )


def plan_edits(
    store: Store,
    llm: LLMProvider,
    resume: Resume,
    profile: JobProfile,
    *,
    mode: str = "realistic",
    confirmed: list[Confirmed] | None = None,
) -> Plan:
    """Realistic mode only uses evidence from the data. Stretch mode also uses skills you
    confirm (`confirmed`), and may reword more of the resume."""
    data = store.require_experience()
    bullets = resume.layout.bullets
    resume_text = (
        " ".join(b.text for b in bullets)
        + " "
        + " ".join(f"{k.label} {' '.join(k.values)}" for k in resume.layout.skills)
    )
    share = STRETCH_EDIT_SHARE if mode == "stretch" else MAX_EDIT_SHARE
    plan = Plan(budget=max(1, math.floor(len(bullets) * share)), mode=mode)
    confirmed = (confirmed or []) if mode == "stretch" else []
    confirmed_names = {c.name.casefold() for c in confirmed}
    plan.gaps = [
        r for r in profile.requirements if not r.backed and r.name.casefold() not in confirmed_names
    ]

    targets = []
    for requirement in sorted((r for r in profile.requirements if r.backed), key=_priority):
        if shows(resume_text, requirement_terms(requirement, data)):
            plan.already_shown.append(requirement.name)
        elif requirement.name.casefold() not in confirmed_names:
            targets.append(requirement)
    if not targets and not confirmed:
        return plan

    projects_of = bullet_projects(store, llm, resume)
    editable = [b for b in bullets if not resume.editable_styles(b)]
    hosts: dict[str, tuple[Bullet, list[Requirement]]] = {}
    for requirement in targets:
        host = next(
            (
                b
                for project in requirement.evidence_projects
                for b in editable
                if projects_of.get(b.id) == project
                and (b.id in hosts or len(hosts) < plan.budget)
                and (b.id not in hosts or len(hosts[b.id][1]) < 2)
            ),
            None,
        )
        if host is None:
            plan.unplaced.append(requirement.name)
            continue
        hosts.setdefault(host.id, (host, []))[1].append(requirement)

    for bullet, requirements in hosts.values():
        names = [r.name for r in requirements]
        project_id = projects_of[bullet.id]
        evidence = []
        for name in names:
            evidence += [e for e in evidence_for(store, llm, name, project_id) if e not in evidence]
        evidence_text = " ".join(text for _, text in evidence)
        before = resume.markup(bullet.id)
        max_chars = int(len(plain(before)) * 1.05)
        terms = set().union(*(requirement_terms(r, data) for r in requirements))
        feedback = None
        for _ in range(FIT_RETRIES + 1):
            after = rewrite(llm, before, names, evidence, max_chars, feedback)
            feedback = _problem(
                resume, bullet, before, after, evidence_text, data, project_id, terms
            )
            if feedback is None:
                titles = [title for title, _ in evidence]
                plan.edits.append(ProposedEdit(bullet, before, after, names, project_id, titles))
                break
        else:
            plan.rejected.append((bullet.id, feedback or "no acceptable rewrite"))
    placed = {n for e in plan.edits for n in e.requirements}
    for _, requirements in hosts.values():
        plan.unplaced += [r.name for r in requirements if r.name not in placed]
    # What no bullet could show may still belong in the skills section.
    leftover = [r for r in targets if r.name in plan.unplaced]
    changed: dict[str, list[str]] = {}
    skill_edits, plan.unplaced = _skill_row_edits(resume, profile, leftover, data, changed)
    plan.edits += skill_edits
    if confirmed:
        _confirmed_edits(llm, resume, profile, confirmed, data, plan, changed, projects_of)
    return plan
