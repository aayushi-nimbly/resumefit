from pathlib import Path

import pymupdf
import pytest

from resumefit.resume.document import Resume
from resumefit.resume.fonts import match_fonts
from resumefit.resume.layout import parse_layout
from resumefit.resume.markup import Piece, parse_markup, plain, to_markup
from resumefit.resume.writer import Edit, original_lines
from tests.resume_fixture import FONTS, build_resume


@pytest.fixture(scope="module")
def pdf(tmp_path_factory) -> Path:
    return build_resume(tmp_path_factory.mktemp("resume") / "resume.pdf")


@pytest.fixture(scope="module")
def resume(pdf: Path) -> Resume:
    return Resume.open(pdf, [FONTS])


# ---------- markup ----------


def test_markup_round_trip():
    pieces = [Piece("Built", False), Piece(" Smart Insights", True), Piece(", a live", False)]
    assert to_markup(pieces) == "Built **Smart Insights**, a live"
    assert parse_markup("a **b** c") == [Piece("a ", False), Piece("b", True), Piece(" c", False)]
    assert plain("x **y** z") == "x y z"
    assert parse_markup("2 ** 3") == [Piece("2 ** 3", False)]


# ---------- layout ----------


def test_layout_finds_sections_entries_and_bullets(resume: Resume):
    layout = resume.layout
    assert [s.title for s in layout.sections] == ["Skills", "Experience", "Education"]
    assert [b.line_count for b in layout.bullets] == [2, 1, 2]
    experience = layout.section("experience")
    assert experience.entries[0].heading[0].text == "Acme Logistics 2023 - Present"
    assert experience.entries[0].heading[1].text == "Software Engineer"
    assert layout.section("education").entries[0].title == "State University"


def test_layout_reads_skills(resume: Resume):
    skills = resume.layout.skills
    assert [(k.label, k.values) for k in skills] == [
        ("Languages", ["Python", "TypeScript", "SQL"]),
        ("Databases", ["PostgreSQL", "MongoDB", "Redis"]),
    ]


def test_bullet_keeps_bold_phrases(resume: Resume):
    assert resume.markup("b1").startswith("Built a **webhook delivery service** with retries")
    assert "**2M events/day**" in resume.markup("b1")
    assert "(**60%**" not in resume.markup("b2")
    assert "by **60%** by" in resume.markup("b2")


def test_text_only_pdf_is_required(tmp_path: Path):
    path = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(50, 50, 200, 200), fill=(0, 0, 0))
    doc.save(path)
    with pytest.raises(ValueError, match="no extractable text"):
        parse_layout(path)


# ---------- fonts ----------


def test_fonts_match_by_measured_widths(resume: Resume):
    usable = [m for m in resume.fonts.matched.values() if m.usable]
    assert {m.key.bold for m in usable} == {True, False}
    assert all(m.mean_error < 0.05 for m in usable)
    assert not resume.fonts.unmatched


def test_no_font_files_means_unmatched(pdf: Path, tmp_path: Path):
    spans = [s for b in parse_layout(pdf).bullets for r in b.rows for s in r.spans]
    report = match_fonts(spans, [tmp_path])
    assert not report.matched
    assert all("no font file" in why for why in report.unmatched.values())


# ---------- writing ----------


def test_rewrapping_reproduces_original_line_breaks(resume: Resume):
    from resumefit.resume.writer import bullet_typesetter

    for bullet in resume.layout.bullets:
        setter = bullet_typesetter(bullet, resume.fonts)
        lines = original_lines(bullet)
        rewrapped = setter.wrap([w for line in lines for w in line], resume.wrap_width)
        got = [[w.text for w in line.words] for line in rewrapped]
        assert got == [[w.text for w in line] for line in lines]


def test_edit_changes_only_the_bullet(resume: Resume, tmp_path: Path):
    new = "Cut search latency by **60%** with targeted PostgreSQL indexes"
    outcome = resume.apply([Edit(resume.bullet("b2"), new)], tmp_path / "out.pdf")

    assert outcome.verification.changed_pixels_outside == 0
    assert outcome.verification.text_ok == {"b2": True}
    edited = Resume.open(outcome.path, [FONTS])
    assert edited.markup("b2") == new
    assert edited.markup("b1") == resume.markup("b1")
    assert len(edited.layout.bullets) == 3


def test_unchanged_rewrite_looks_identical(resume: Resume, tmp_path: Path):
    edits = [Edit(b, resume.markup(b.id)) for b in resume.layout.bullets]
    outcome = resume.apply(edits, tmp_path / "same.pdf")
    assert outcome.verification.ok

    def pixels(path):
        pix = pymupdf.open(path)[0].get_pixmap(dpi=100, alpha=False)
        return pix.samples

    before, after = pixels(resume.layout.path), pixels(outcome.path)
    different = sum(abs(a - b) > 64 for a, b in zip(before, after, strict=True))
    assert different < len(before) * 0.0005


def test_edit_that_changes_line_count_is_refused(resume: Resume):
    longer = resume.markup("b2") + " and rewrote the ranking so results stay relevant at scale"
    assert "needs 2 line(s)" in resume.check(Edit(resume.bullet("b2"), longer))
    shorter = "Built a **webhook service**"
    assert "lengthen it" in resume.check(Edit(resume.bullet("b1"), shorter))


def test_missing_glyphs_are_refused(resume: Resume):
    problem = resume.check(Edit(resume.bullet("b2"), "Cut latency by **60%** for café search"))
    assert problem and "é" in problem


def test_unknown_bullet(resume: Resume):
    with pytest.raises(KeyError):
        resume.bullet("b99")


def test_fetch_google_font_tries_shorter_family_names(tmp_path: Path):
    import httpx

    from resumefit.resume.fonts import fetch_google_font

    requested = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        if request.url.path.endswith("/ofl/nunitosans"):
            listing = [
                {"type": "file", "name": "NunitoSans.ttf", "download_url": "https://x/f.ttf"},
                {"type": "file", "name": "OFL.txt", "download_url": "https://x/OFL.txt"},
            ]
            return httpx.Response(200, json=listing)
        if request.url.host == "x":
            return httpx.Response(200, content=b"font-bytes")
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    saved = fetch_google_font("Nunito Sans 12pt ExtraLight", tmp_path, client)

    assert [p.name for p in saved] == ["NunitoSans.ttf"]
    assert (tmp_path / "NunitoSans.ttf").read_bytes() == b"font-bytes"
    assert any(p.endswith("/nunitosans12ptextralight") for p in requested)
