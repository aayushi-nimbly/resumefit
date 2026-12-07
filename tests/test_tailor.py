import json
import shutil
from pathlib import Path

import httpx
import pytest

from resumefit import planner
from resumefit.jd import JDError, JobDescription, load_jd
from resumefit.library import find_reusable, list_entries, requirement_terms, shows
from resumefit.planner import (
    best_row,
    candidate_projects,
    entry_dates,
    honesty_problems,
    project_dates,
)
from resumefit.requirements import Category, Requirement, analyse, extract_profile
from resumefit.resume.document import Resume
from resumefit.store import Store
from resumefit.tailor import finish, prepare
from tests.fakes import FakeLLM
from tests.resume_fixture import FONTS, build_resume

JD_TEXT = """Backend Engineer at Freightly
We are hiring a backend engineer to build our shipment platform. You will design services in
Python and own data in PostgreSQL, including schema migrations with Alembic, and work on
zero-downtime database migrations. Experience with Kafka is required. Nice to have: Redis.
"""

PROFILE = {
    "role": "Backend Engineer",
    "category": "Backend",
    "seniority": "mid",
    "company": "Freightly",
    "required": [
        {"name": "Python", "type": "technology"},
        {"name": "PostgreSQL", "type": "technology"},
        {"name": "Alembic", "type": "technology"},
        {"name": "Kafka", "type": "technology"},
    ],
    "nice_to_have": [{"name": "Redis", "type": "technology"}],
}


def llm_for(profile: dict, rewrite: str = "") -> FakeLLM:
    def reply(messages):
        system = messages[0].content
        if system.startswith("Read the job description"):
            return json.dumps(profile)
        if system.startswith("A resume's skills section"):
            return json.dumps({"row": "s2"})
        return json.dumps({"text": rewrite})

    return FakeLLM(reply=reply)


@pytest.fixture
def base(tmp_path: Path) -> Path:
    return build_resume(tmp_path / "resume.pdf")


@pytest.fixture
def jd() -> JobDescription:
    return JobDescription(JD_TEXT * 2, "text")


# ---------- JD intake ----------


def test_jd_from_text_and_too_short():
    assert load_jd(JD_TEXT * 2).source == "text"
    with pytest.raises(JDError, match="paste the full text"):
        load_jd("Backend engineer, Python")


def test_jd_fingerprint_ignores_formatting():
    a = JobDescription("Backend  Engineer.\nPython, PostgreSQL!", "text")
    b = JobDescription("backend engineer python postgresql", "text")
    assert a.fingerprint == b.fingerprint


def test_jd_url_uses_json_ld_job_posting():
    posting = {
        "@context": "https://schema.org",
        "@type": "JobPosting",
        "title": "Backend Engineer",
        "hiringOrganization": {"@type": "Organization", "name": "Freightly"},
        "description": "<p>" + JD_TEXT.replace("\n", " ") * 2 + "</p><ul><li>Kafka</li></ul>",
    }
    page = (
        '<html><head><script type="application/ld+json">'
        + json.dumps(posting)
        + "</script></head><body>Apply now</body></html>"
    )
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=page)))
    jd = load_jd("https://jobs.example.com/123", client)
    assert jd.company == "Freightly"
    assert jd.title == "Backend Engineer"
    assert "Alembic" in jd.text and "- Kafka" in jd.text


def test_jd_url_that_needs_login_says_paste_text():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403)))
    with pytest.raises(JDError, match="paste the job description text"):
        load_jd("https://www.linkedin.com/jobs/view/1", client)


# ---------- requirements ----------


def test_profile_extraction_and_unknown_category_falls_back():
    profile = extract_profile(llm_for({**PROFILE, "category": "Wizardry"}), JD_TEXT)
    assert profile.category == Category.other
    assert [r.importance for r in profile.requirements] == ["required"] * 4 + ["nice_to_have"]


def test_coverage_is_decided_from_the_data(loaded: Store):
    profile = analyse(loaded, llm_for(PROFILE), JD_TEXT)
    coverage = {r.name: r.coverage for r in profile.requirements}
    assert coverage["Python"] == "strong"
    assert coverage["Alembic"] == "strong"
    assert coverage["Kafka"] == "none"  # only discussed
    assert coverage["Redis"] == "partial"  # used an existing setup


def test_requirement_terms_cover_aliases_and_short_forms(loaded: Store):
    data = loaded.require_experience()
    assert shows("Built on Postgres", requirement_terms(Requirement("PostgreSQL"), data))
    assert shows("queue-based pipeline", requirement_terms(Requirement("message queues"), data))
    assert not shows("Built on MySQL", requirement_terms(Requirement("PostgreSQL"), data))


# ---------- planner checks ----------


def test_honesty_rejects_invented_or_dropped_numbers(loaded: Store):
    data = loaded.require_experience()
    before = "Cut search latency by **60%** with PostgreSQL indexes"
    evidence = "Search latency dropped after adding indexes"
    invented = honesty_problems(
        before,
        "Cut search latency by **75%** with PostgreSQL indexes",
        evidence,
        data,
        "proj-shipment-search-performance",
    )
    assert any("75" in p for p in invented)
    dropped = honesty_problems(
        before,
        "Cut search latency with PostgreSQL indexes",
        evidence,
        data,
        "proj-shipment-search-performance",
    )
    assert any("dropped the original numbers" in p for p in dropped)


def test_honesty_rejects_skills_not_used_in_that_project(loaded: Store):
    data = loaded.require_experience()
    problems = honesty_problems(
        "Built a webhook delivery service with retries",
        "Built a Kafka webhook delivery service with retries",
        "webhook delivery retries Kafka was discussed",
        data,
        "proj-webhook-delivery",
    )
    assert any("Kafka" in p for p in problems)


def test_honesty_rejects_a_rewrite_that_replaces_the_achievement(loaded: Store):
    data = loaded.require_experience()
    problems = honesty_problems(
        "Improved platform reliability after an outage, adding read timeouts and retries",
        "Deployed FastAPI services with PostgreSQL",
        "FastAPI PostgreSQL deployed services",
        data,
        "proj-webhook-delivery",
    )
    assert any("kept only" in p for p in problems)


def test_bullets_only_map_to_projects_inside_their_dates(loaded: Store, base: Path):
    resume = Resume.open(base, [FONTS])
    entry = resume.layout.section("experience").entries[0]
    assert entry_dates(entry)[0].year == 2023
    data = loaded.require_experience()
    assert candidate_projects(entry, data, project_dates(data))

    entry.heading[0].spans[-1].text = "2019 - 2020"
    assert candidate_projects(entry, data, project_dates(data)) == []


def test_skills_go_to_the_row_of_their_category(loaded: Store, base: Path):
    rows = Resume.open(base, [FONTS]).layout.skills
    data = loaded.require_experience()
    assert best_row("Alembic", rows, data).label == "Databases"
    assert best_row("FastAPI", rows, data) is None  # no Backend row: never forced in


# ---------- tailor and library ----------


def test_tailor_then_reuse(loaded: Store, base: Path, jd: JobDescription, tmp_path: Path):
    library, out = tmp_path / "library", tmp_path / "out"
    prepared = prepare(loaded, llm_for(PROFILE), jd, base, [FONTS])

    assert prepared.decision.reuse is None
    plan = prepared.plan
    assert [r.name for r in plan.gaps] == ["Kafka"]
    assert "Python" in plan.already_shown
    skill_edit = next(e for e in plan.edits if e.bullet.id.startswith("s"))
    assert skill_edit.after.endswith("Alembic")

    done = finish(loaded, prepared, plan.edits, base, library, out)
    assert done.output.exists() and done.entry.pdf_path.exists()
    assert "Alembic" in done.shown_after and "Alembic" not in done.shown_before
    assert [e.category for e in list_entries(loaded)] == ["Backend"]

    # The same JD again: returned straight away, without asking the model anything.
    llm = llm_for(PROFILE)
    again = prepare(loaded, llm, jd, base, [FONTS])
    assert again.decision.exact and again.decision.reuse.entry.id == done.entry.id
    assert llm.chat_calls == []

    # A different JD asking for the same things: the library resume is reused.
    other = JobDescription("Another posting. " + JD_TEXT * 2, "text")
    similar = prepare(loaded, llm_for(PROFILE), other, base, [FONTS])
    assert not similar.decision.exact
    assert similar.decision.reuse.entry.id == done.entry.id
    assert similar.decision.reuse.score == 1.0

    # A different category is never reused.
    frontend = prepare(loaded, llm_for({**PROFILE, "category": "Frontend"}), other, base, [FONTS])
    assert frontend.decision.reuse is None


def test_changed_base_resume_is_never_reused(
    loaded: Store, base: Path, jd: JobDescription, tmp_path: Path
):
    prepared = prepare(loaded, llm_for(PROFILE), jd, base, [FONTS])
    finish(loaded, prepared, [], base, tmp_path / "library", tmp_path / "out")

    changed = tmp_path / "changed.pdf"
    shutil.copyfile(base, changed)
    with changed.open("ab") as f:
        f.write(b"\n% edited\n")
    decision = find_reusable(loaded, jd, None, changed)
    assert decision.reuse is None


def test_bullet_rewrite_end_to_end(
    loaded: Store, base: Path, jd: JobDescription, tmp_path: Path, monkeypatch
):
    # The fake embeddings are crude, so accept weaker bullet-project matches here.
    monkeypatch.setattr(planner, "MAPPING_MIN_SIMILARITY", 0.0)
    monkeypatch.setattr(planner, "MAPPING_MIN_HITS", 1)
    profile = {
        **PROFILE,
        "required": [{"name": "Pytest", "type": "technology"}],
        "nice_to_have": [],
    }
    rewrite = (
        "Built a **webhook delivery service** with retries and a dead-letter queue, tested with "
        "Pytest, handling **2M events/day** for partner integrations across regions"
    )
    prepared = prepare(loaded, llm_for(profile, rewrite), jd, base, [FONTS])
    edits = [e for e in prepared.plan.edits if e.bullet.id.startswith("b")]
    assert edits, prepared.plan
    done = finish(loaded, prepared, edits, base, tmp_path / "library", tmp_path / "out")
    assert "Pytest" in done.entry.resume_text
    assert done.entry.edits[0]["requirements"] == ["Pytest"]


def test_fundamentals_are_implied_by_production_work(loaded: Store):
    from resumefit.requirements import fundamentals

    data = loaded.require_experience()
    data.pull_requests = data.pull_requests * 3  # enough merged PRs for "implied"
    coverage, reason = fundamentals(data, "Code reviews")
    assert coverage == "strong" and "code review" in reason
    coverage, reason = fundamentals(data, "OOP and design patterns")
    assert coverage == "partial" and reason.startswith("Implied")
    assert fundamentals(data, "Kubernetes") is None


def test_skill_labels_and_kinds(base: Path):
    from resumefit.planner import _kind_row, skill_label
    from resumefit.requirements import YEARS

    assert skill_label("experience doing code reviews") == "Code Reviews"
    assert skill_label("Strong knowledge of design patterns") == "Design Patterns"
    assert skill_label("OOP") == "OOP"
    rows = Resume.open(base, [FONTS]).layout.skills
    assert _kind_row("PostgreSQL", rows).label == "Databases"
    assert _kind_row("Kubernetes", rows) is None  # no cloud row in the fixture: never forced
    assert YEARS.search("3+ years of backend development")
    assert YEARS.search("2-4 yrs experience")
    assert not YEARS.search("Python 3")


def test_years_are_not_requirements():
    profile = {
        **PROFILE,
        "required": [*PROFILE["required"], {"name": "3+ years of backend work", "type": "concept"}],
    }
    names = [r.name for r in extract_profile(llm_for(profile), JD_TEXT).requirements]
    assert "3+ years of backend work" not in names


def test_rewrites_must_keep_key_bold_phrases(loaded: Store):
    data = loaded.require_experience()
    before = "Built **Smart Insights**, a live **multi-agent assistant** for operations managers"
    after = "Built a live event-driven assistant for operations managers"
    problems = honesty_problems(before, after, "", data, "proj-webhook-delivery")
    assert any("Smart Insights" in p for p in problems)
    # A confirmed swap may change the technology inside a bold phrase.
    swapped = honesty_problems(
        "Built **Django REST services** for partners",
        "Built **FastAPI REST services** for partners",
        "",
        data,
        "",
        frozenset({"fastapi"}),
        swapped="Django",
    )
    assert not any("key phrases" in p for p in swapped)


def test_protected_rewrite_restores_bold_phrases():
    from resumefit.planner import rewrite

    seen = {}

    def reply(messages):
        seen["user"] = messages[1].content
        return json.dumps({"text": "Led [K1] for partners, serving [K2]"})

    out = rewrite(
        FakeLLM(reply=reply),
        "Built **webhook delivery** serving **2M events/day**",
        ["Python"],
        [],
        200,
        protect=True,
    )
    assert "**" not in seen["user"]  # the model never saw the phrases
    assert out == "Led **webhook delivery** for partners, serving **2M events/day**"


def test_swaps_prefer_the_same_ecosystem_and_follow_your_note(loaded: Store, tmp_path: Path):
    from resumefit.planner import _ecosystem, note_bullets, technologies

    assert _ecosystem("FastAPI") == _ecosystem("Django") == "python"
    assert _ecosystem("Express") == "node"
    data = loaded.require_experience()
    assert technologies("Built Node.js/Express and Django REST services", data) >= {
        "Node.js",
        "Django",
    }
    resume = Resume.open(build_resume(tmp_path / "r.pdf"), [FONTS])
    assert note_bullets("", resume) is None
    assert [b.id for b in note_bullets("at Acme Logistics", resume)] == ["b1", "b2", "b3"]
