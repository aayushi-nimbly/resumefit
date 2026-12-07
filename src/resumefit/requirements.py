"""What a job asks for, what kind of role it is, and how well the engineer's experience covers it.

The model extracts the requirements the JD states and classifies the role into a fixed set of
categories (so resumes group consistently). Coverage is decided by code from the data, never by
the model, in this order (ported from WorkStory AI's interview prep):
1. a known skill (or alias): the strongest recorded involvement;
2. a common JD term mapped in `vocabulary.py` ("distributed systems", "message queues");
3. an engineering category: how many projects belong to it;
4. engineering fundamentals that sustained production work implies (code review, version
   control, OOP, design patterns, ...), stated as implied and with the reason;
5. a named technology that is not a known skill: it must literally appear in the work;
6. any other concept: similarity of the closest evidence (hybrid search).
"""

import json
import re
from dataclasses import asdict, dataclass, field
from enum import StrEnum

from resumefit.experience.lookup import INVOLVEMENT_RANK, NOT_USED
from resumefit.experience.models import ExperienceFile
from resumefit.llm import ChatMessage, LLMProvider
from resumefit.retrieval import SearchMode, search
from resumefit.store import Store
from resumefit.vocabulary import normalise, targets_for

MAX_REQUIREMENTS = 20
YEARS = re.compile(r"\b\d+\s*\+?\s*(?:-\s*\d+\s*)?(?:years?|yrs?)\b", re.IGNORECASE)
EVIDENCE_PROJECTS = 3

# Similarity thresholds for concepts (nomic-embed-text, cosine), measured on real data in
# WorkStory AI: topics the engineer clearly has scored 0.665-0.77; topics they clearly lack
# scored up to 0.64. Between 0.62 and 0.66 the two overlap.
STRONG_SIMILARITY = 0.66
PARTIAL_SIMILARITY = 0.62
CATEGORY_STRONG_PROJECTS = 2

HANDS_ON = {"implemented", "collaborated"}
INDIRECT = {"modified", "used"}


class Category(StrEnum):
    """Fixed role categories, so resumes for similar jobs land in the same group."""

    backend = "Backend"
    full_stack = "Full-stack"
    frontend = "Frontend"
    ai_ml = "AI/ML & GenAI"
    data = "Data"
    platform = "DevOps & Platform"
    mobile = "Mobile"
    other = "Other"


class Coverage(StrEnum):
    strong = "strong"
    partial = "partial"
    none = "none"


@dataclass
class Requirement:
    name: str
    type: str = "concept"  # "technology" | "concept"
    importance: str = "required"  # "required" | "nice_to_have"
    coverage: str = Coverage.none.value
    reason: str = ""
    evidence_projects: list[str] = field(default_factory=list)

    @property
    def backed(self) -> bool:
        return self.coverage != Coverage.none.value


@dataclass
class JobProfile:
    role: str
    category: Category
    seniority: str | None
    company: str | None
    requirements: list[Requirement]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["category"] = self.category.value
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "JobProfile":
        return cls(
            role=data["role"],
            category=Category(data["category"]),
            seniority=data.get("seniority"),
            company=data.get("company"),
            requirements=[Requirement(**r) for r in data.get("requirements", [])],
        )


# ---------- extraction ----------

JD_PROMPT = f"""\
Read the job description and return:
- role: the job title, short ("Backend Engineer").
- category: the closest of {", ".join(f'"{c.value}"' for c in Category)}. Use "AI/ML & GenAI" \
only when building AI/ML or LLM features is a core part of the job. Use "Full-stack" only when \
both frontend and backend work are required.
- seniority: "intern", "junior", "mid", "senior", "staff" or "lead"; null if unclear.
- company: the hiring company's name, or null.
- required / nice_to_have: the technical requirements the text actually states; never add your \
own. Use short canonical names ("PostgreSQL", not "Postgres DB"). Put anything marked preferred, \
bonus, plus or nice to have in "nice_to_have". Split lists ("Kafka or RabbitMQ" -> "Kafka", \
"RabbitMQ"). Skip soft skills, degrees and years of experience."""

_REQUIREMENT_LIST = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "type": {"type": "string", "enum": ["technology", "concept"]},
        },
        "required": ["name", "type"],
    },
}
JD_SCHEMA = {
    "type": "object",
    "properties": {
        "role": {"type": "string"},
        "category": {"type": "string", "enum": [c.value for c in Category]},
        "seniority": {"type": ["string", "null"]},
        "company": {"type": ["string", "null"]},
        "required": _REQUIREMENT_LIST,
        "nice_to_have": _REQUIREMENT_LIST,
    },
    "required": ["role", "category", "seniority", "company", "required", "nice_to_have"],
}


def chat_json(llm: LLMProvider, system: str, user: str, schema: dict) -> dict:
    messages = [ChatMessage("system", system), ChatMessage("user", user)]
    last_error: Exception | None = None
    for _ in range(2):
        reply = llm.chat(messages, json_schema=schema)
        try:
            match = re.search(r"\{.*\}", reply, re.DOTALL)
            return json.loads(match.group(0) if match else reply)
        except (json.JSONDecodeError, AttributeError) as exc:
            last_error = exc
    raise ValueError(f"model did not return valid JSON: {last_error}")


def _category(value: object) -> Category:
    try:
        return Category(str(value))
    except ValueError:
        return Category.other


def extract_profile(llm: LLMProvider, jd_text: str, company: str | None = None) -> JobProfile:
    data = chat_json(llm, JD_PROMPT, f"Job description:\n\n{jd_text}", JD_SCHEMA)
    requirements: list[Requirement] = []
    seen: set[str] = set()
    for importance in ("required", "nice_to_have"):
        for item in data.get(importance) or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if YEARS.search(name):
                continue  # "3+ years of backend development" is not a skill to show
            if name and name.casefold() not in seen:
                seen.add(name.casefold())
                kind = (
                    item.get("type") if item.get("type") in ("technology", "concept") else "concept"
                )
                requirements.append(Requirement(name, kind, importance))
    return JobProfile(
        role=str(data.get("role") or "Software Engineer").strip(),
        category=_category(data.get("category")),
        seniority=data.get("seniority") or None,
        company=company or data.get("company") or None,
        requirements=requirements[:MAX_REQUIREMENTS],
    )


# ---------- coverage ----------


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9.+#/-]+", text.lower()))


def _skill_index(data: ExperienceFile) -> dict[str, str]:
    index: dict[str, str] = {}
    for skill in data.skills:
        index[skill.name.casefold()] = skill.name
        for alias in skill.aliases:
            index.setdefault(alias.casefold(), skill.name)
    return index


def _skill_links(data: ExperienceFile, match) -> list[tuple[str, str, str]]:
    """(project id, skill name, involvement) for skills where `match(name)` is true."""
    return [
        (p.id, link.name, link.involvement.value)
        for p in data.projects
        for link in p.skills
        if match(link.name)
    ]


def _category_project_ids(data: ExperienceFile, name: str) -> list[str]:
    return [p.id for p in data.projects if name in p.categories]


def _vocabulary_projects(data: ExperienceFile, phrase: str) -> tuple[bool, list[str], str] | None:
    """(any hands-on skill, project ids, description) for mapped JD terms."""
    targets = targets_for(phrase)
    if not targets:
        return None
    hands_on = False
    projects: list[str] = []
    names: list[str] = []
    categories = {c.name for c in data.categories}
    for target in targets:
        kind, _, value = target.partition(":")
        if kind == "category":
            if value not in categories:
                continue
            ids = _category_project_ids(data, value)
            if ids:
                names.append(value)
                projects += [i for i in ids if i not in projects]
            hands_on |= len(ids) >= CATEGORY_STRONG_PROJECTS
            continue
        links = _skill_links(
            data,
            (lambda n, v=value: n == v)
            if kind == "skill"
            else (lambda n, v=value: n.startswith(v)),
        )
        real = [link for link in links if link[2] not in NOT_USED]
        if real:
            names += [n for n in dict.fromkeys(link[1] for link in real) if n not in names]
            projects += [link[0] for link in real if link[0] not in projects]
            hands_on |= any(link[2] in HANDS_ON for link in real)
    if not projects:
        return None
    return hands_on, projects, ", ".join(names[:4])


def _category_match(data: ExperienceFile, requirement: Requirement) -> tuple[str, list[str]] | None:
    """A category whose name contains every word of the requirement ("Observability")."""
    words = _words(normalise(requirement.name)) - {"and", "&"}
    if not words:
        return None
    for category in data.categories:
        if words <= _words(category.name):
            return category.name, _category_project_ids(data, category.name)
    return None


def _term_projects(store: Store, term: str) -> list[str]:
    """Projects whose chunks literally mention the term (case-insensitive, whole word)."""
    pattern = re.compile(rf"(?<![\w]){re.escape(term.lower())}(?![\w])")
    ids = [
        c.project_id
        for c in store.chunks().values()
        if c.project_id and pattern.search(c.content.lower())
    ]
    return list(dict.fromkeys(ids))


# Fundamentals every engineer with sustained production work has, but that PR text rarely names.
# "proven" ones are part of how every merged PR is made (it was version-controlled and reviewed);
# "implied" ones (OOP, design patterns, ...) are a reasonable inference, so only partly backed.
PROVEN_BY_PRS = {
    "code review": "every one of your {prs} merged PRs went through code review",
    "code reviews": "every one of your {prs} merged PRs went through code review",
    "peer review": "every one of your {prs} merged PRs went through code review",
    "pull requests": "you have {prs} merged pull requests",
    "version control": "all {prs} of your merged PRs are in Git",
    "git": "all {prs} of your merged PRs are in Git",
}
IMPLIED_BY_PRS = [
    "oop",
    "object oriented",
    "object-oriented",
    "design patterns",
    "design pattern",
    "solid principles",
    "solid",
    "clean code",
    "data structures",
    "algorithms",
    "debugging",
    "problem solving",
    "software design",
    "software development lifecycle",
    "sdlc",
    "agile",
    "scrum",
    "code quality",
]
MIN_PRS_PROVEN = 10  # merged PRs needed before process skills count as proven
MIN_PRS_IMPLIED = 50  # merged PRs (or 5 projects) needed before fundamentals count as implied


def fundamentals(data: ExperienceFile, name: str) -> tuple[Coverage, str] | None:
    """Coverage for an engineering fundamental, implied by the amount of production work."""
    phrase = f" {normalise(name)} "
    merged = sum(pr.status.value == "merged" for pr in data.pull_requests)

    def says(term: str) -> bool:
        return re.search(rf"(?<![\w]){re.escape(term)}(?![\w])", phrase) is not None

    for term, why in PROVEN_BY_PRS.items():
        if says(term) and merged >= MIN_PRS_PROVEN:
            return Coverage.strong, "Proven by your process: " + why.format(prs=merged)
    if any(says(term) for term in IMPLIED_BY_PRS):
        if merged >= MIN_PRS_IMPLIED or len(data.projects) >= 5:
            work = f"{merged} merged PRs" if merged else f"{len(data.projects)} projects"
            return Coverage.partial, f"Implied by {work} of production code (not shown directly)"
    return None


def assess(store: Store, llm: LLMProvider, requirement: Requirement) -> Requirement:
    data = store.require_experience()

    def decide(coverage: Coverage, reason: str, projects: list[str]) -> Requirement:
        requirement.coverage = coverage.value
        requirement.reason = reason
        requirement.evidence_projects = (
            [] if coverage == Coverage.none else projects[:EVIDENCE_PROJECTS]
        )
        return requirement

    # 1. A known skill: involvement decides ("Python fundamentals" counts as "Python").
    skills = _skill_index(data)
    skill = skills.get(requirement.name.casefold()) or skills.get(normalise(requirement.name))
    if skill is not None:
        links = sorted(
            _skill_links(data, lambda n: n == skill), key=lambda link: INVOLVEMENT_RANK[link[2]]
        )
        if links:
            best = links[0][2]
            real = [link[0] for link in links if link[2] not in NOT_USED]
            if best in HANDS_ON:
                hands_on = sum(link[2] in HANDS_ON for link in links)
                return decide(Coverage.strong, f"Hands-on in {hands_on} project(s)", real)
            if best in INDIRECT:
                return decide(Coverage.partial, f"Worked with an existing {skill} setup", real)
            return decide(Coverage.none, f"Only {best}, not used hands-on", [])

    # 2. A common JD term mapped to skills/categories in the data.
    mapped = _vocabulary_projects(data, requirement.name)
    if mapped is not None:
        hands_on, projects, via = mapped
        return decide(Coverage.strong if hands_on else Coverage.partial, f"Via {via}", projects)

    # 3. An engineering category.
    category = _category_match(data, requirement)
    if category is not None:
        name, ids = category
        if len(ids) >= CATEGORY_STRONG_PROJECTS:
            return decide(Coverage.strong, f"{len(ids)} projects in {name}", ids)
        if ids:
            return decide(Coverage.partial, f"1 project in {name}", ids)

    # 4. Fundamentals implied by sustained production work.
    implied = fundamentals(data, requirement.name)
    if implied is not None:
        coverage, reason = implied
        return decide(coverage, reason, [p.id for p in data.projects][:EVIDENCE_PROJECTS])

    # 5. A named technology that isn't a known skill must appear literally in the work.
    if requirement.type == "technology":
        mentioned = _term_projects(store, requirement.name)
        if not mentioned:
            return decide(Coverage.none, "No evidence found in your experience", [])
        return decide(Coverage.partial, f"Mentioned in {len(mentioned)} project(s)", mentioned)

    # 6. A concept: closest evidence by meaning.
    result = search(store, llm, requirement.name, mode=SearchMode.hybrid, limit=8)
    best_similarity = max((h.vector_score or 0.0) for h in result.hits) if result.hits else 0.0
    projects = list(dict.fromkeys(h.chunk.project_id for h in result.hits if h.chunk.project_id))
    if best_similarity >= STRONG_SIMILARITY:
        return decide(Coverage.strong, "Closely matching evidence in your projects", projects)
    if best_similarity >= PARTIAL_SIMILARITY:
        return decide(Coverage.partial, "Related evidence, not a direct match", projects)
    return decide(Coverage.none, "No evidence found in your experience", [])


def analyse(store: Store, llm: LLMProvider, jd_text: str, company: str | None = None) -> JobProfile:
    profile = extract_profile(llm, jd_text, company)
    profile.requirements = [assess(store, llm, r) for r in profile.requirements]
    return profile
