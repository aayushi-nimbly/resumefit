"""Read a resume PDF into a structured layout: sections, entries, bullets and their positions.

A PDF has no notion of bullets or sections, only positioned text. This module rebuilds that
structure from the text spans PyMuPDF extracts, using a few robust signals:

- rows:      spans on the same baseline form one visual row (PyMuPDF may split a row into
             several "lines", e.g. a role on the left and its dates on the right);
- headings:  rows in a larger font than the body, or short all-caps bold rows ("EXPERIENCE");
- bullets:   rows starting with a bullet glyph; following rows indented to the bullet's text
             are its continuation lines;
- skills:    "Label: values" rows in a section whose title mentions skills.

Every bullet keeps its exact lines and style runs, so a writer can replace the text in place
with the same font, size and color, and knows how much room it has.
"""

import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

BULLET_GLYPHS = "•◦▪▫●○■□‣⁃–-*·"
BOLD_FLAG = 1 << 4
ITALIC_FLAG = 1 << 1
BASELINE_TOLERANCE = 1.5  # points: spans this close vertically are on one row
INDENT_TOLERANCE = 2.0  # points: continuation lines start at the bullet's text x


@dataclass
class Span:
    text: str
    font: str
    size: float
    color: int
    flags: int
    bbox: tuple[float, float, float, float]
    origin: tuple[float, float]

    @property
    def bold(self) -> bool:
        return bool(self.flags & BOLD_FLAG) or "bold" in self.font.lower()

    @property
    def italic(self) -> bool:
        return bool(self.flags & ITALIC_FLAG) or bool(re.search(r"italic|oblique", self.font, re.I))

    def same_style(self, other: "Span") -> bool:
        # Font names alone are not enough: embedded subsets of one family (regular, bold,
        # italic) can share the same name, so the style flags are compared too.
        return (
            self.font == other.font
            and self.bold == other.bold
            and self.italic == other.italic
            and abs(self.size - other.size) < 0.1
            and self.color == other.color
        )


@dataclass
class Row:
    """One visual line of text: spans sharing a baseline, left to right."""

    spans: list[Span]

    @property
    def text(self) -> str:
        return _join(self.spans)

    @property
    def x0(self) -> float:
        return self.spans[0].bbox[0]

    @property
    def x1(self) -> float:
        return max(s.bbox[2] for s in self.spans)

    @property
    def y0(self) -> float:
        return min(s.bbox[1] for s in self.spans)

    @property
    def y1(self) -> float:
        return max(s.bbox[3] for s in self.spans)

    @property
    def baseline(self) -> float:
        return self.spans[0].origin[1]

    @property
    def size(self) -> float:
        """The dominant font size of the row (by characters)."""
        sizes: dict[float, int] = {}
        for s in self.spans:
            sizes[round(s.size, 1)] = sizes.get(round(s.size, 1), 0) + len(s.text.strip())
        return max(sizes, key=sizes.get)

    @property
    def bold(self) -> bool:
        text = [s for s in self.spans if s.text.strip()]
        return bool(text) and all(s.bold for s in text)


@dataclass
class Run:
    """A stretch of text in one style inside a bullet (e.g. a bold phrase)."""

    text: str
    font: str
    size: float
    color: int
    bold: bool
    italic: bool

    @property
    def style(self) -> tuple[str, bool, bool, int]:
        return (self.font, self.bold, self.italic, self.color)


@dataclass
class Bullet:
    id: str
    glyph: Span
    rows: list[Row]  # the text rows, without the glyph
    page: int

    @property
    def text(self) -> str:
        return " ".join(_join(r.spans) for r in self.rows).strip()

    @property
    def text_x0(self) -> float:
        return self.rows[0].x0

    @property
    def line_count(self) -> int:
        return len(self.rows)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (
            self.text_x0,
            min(r.y0 for r in self.rows),
            max(r.x1 for r in self.rows),
            max(r.y1 for r in self.rows),
        )

    def runs(self) -> list[Run]:
        """Text split into style runs, across lines (line breaks become spaces)."""
        runs: list[Run] = []
        spans = [s for r in self.rows for s in r.spans]
        for i, span in enumerate(spans):
            text = span.text
            if i > 0 and _row_start(self.rows, span):
                text = " " + text.lstrip()
            if runs and runs[-1].style == (span.font, span.bold, span.italic, span.color):
                runs[-1].text += text
            else:
                runs.append(Run(text, span.font, span.size, span.color, span.bold, span.italic))
        for run in runs:
            run.text = re.sub(r"\s+", " ", run.text)
        if runs:
            runs[0].text = runs[0].text.lstrip()
            runs[-1].text = runs[-1].text.rstrip()
        return [r for r in runs if r.text]


@dataclass
class SkillLine:
    id: str
    label: str
    values: list[str]
    label_spans: list[Span]
    value_rows: list[Row]
    page: int

    @property
    def values_x0(self) -> float:
        return self.value_rows[0].spans[0].bbox[0]

    def as_bullet(self) -> "Bullet":
        """The values as an editable text block (the label stays as it is)."""
        return Bullet(id=self.id, glyph=self.label_spans[-1], rows=self.value_rows, page=self.page)


@dataclass
class Entry:
    """A role, project or degree: its heading rows, then its bullets."""

    heading: list[Row] = field(default_factory=list)
    bullets: list[Bullet] = field(default_factory=list)

    @property
    def title(self) -> str:
        return self.heading[0].text if self.heading else ""


@dataclass
class Section:
    title: str
    heading: Row | None
    entries: list[Entry] = field(default_factory=list)
    skills: list[SkillLine] = field(default_factory=list)
    other: list[Row] = field(default_factory=list)

    @property
    def bullets(self) -> list[Bullet]:
        return [b for e in self.entries for b in e.bullets]


@dataclass
class ResumeLayout:
    path: Path
    page_count: int
    page_size: tuple[float, float]
    body_size: float
    right_margin: float  # x where body text ends: the width every bullet line can use
    header: list[Row]
    sections: list[Section]

    @property
    def bullets(self) -> list[Bullet]:
        return [b for s in self.sections for b in s.bullets]

    @property
    def skills(self) -> list[SkillLine]:
        return [k for s in self.sections for k in s.skills]

    def section(self, name: str) -> Section | None:
        return next((s for s in self.sections if name.lower() in s.title.lower()), None)


# ---------- extraction ----------


def _join(spans: list[Span]) -> str:
    text = ""
    previous: Span | None = None
    for span in spans:
        if previous is not None and not text.endswith(" ") and not span.text.startswith(" "):
            # A visible gap between spans (e.g. left text and right-aligned dates) is a space.
            if span.bbox[0] - previous.bbox[2] > 0.2 * span.size:
                text += " "
        text += span.text
        previous = span
    return re.sub(r"\s+", " ", text).strip()


def _row_start(rows: list[Row], span: Span) -> bool:
    return any(r.spans and r.spans[0] is span for r in rows)


def extract_rows(page: pymupdf.Page) -> list[Row]:
    spans: list[Span] = []
    for block in page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)["blocks"]:
        for line in block.get("lines", []):
            if line["dir"] != (1.0, 0.0):
                continue  # rotated text is never resume body text
            for s in line["spans"]:
                if not s["text"]:
                    continue
                spans.append(
                    Span(
                        text=s["text"],
                        font=s["font"],
                        size=s["size"],
                        color=s["color"],
                        flags=s["flags"],
                        bbox=tuple(s["bbox"]),
                        origin=tuple(s["origin"]),
                    )
                )
    spans.sort(key=lambda s: (round(s.origin[1], 1), s.bbox[0]))
    rows: list[list[Span]] = []
    for span in spans:
        if rows and abs(rows[-1][0].origin[1] - span.origin[1]) <= BASELINE_TOLERANCE:
            rows[-1].append(span)
        else:
            rows.append([span])
    result = []
    for row in rows:
        row.sort(key=lambda s: s.bbox[0])
        visible = [s for s in row if s.text.strip()]
        if visible:
            result.append(Row(_trim(row)))
    return result


def _trim(spans: list[Span]) -> list[Span]:
    """Drop whitespace-only spans at the start and end of a row."""
    start = next(i for i, s in enumerate(spans) if s.text.strip())
    end = max(i for i, s in enumerate(spans) if s.text.strip())
    return spans[start : end + 1]


# ---------- classification ----------


def _bullet_glyph(row: Row) -> tuple[Span, list[Span]] | None:
    """If the row starts with a bullet glyph, return (glyph span, remaining spans)."""
    first = row.spans[0]
    stripped = first.text.strip()
    if stripped and stripped in BULLET_GLYPHS and len(stripped) == 1:
        rest = _trim(row.spans[1:]) if any(s.text.strip() for s in row.spans[1:]) else []
        return (first, rest) if rest else None
    if stripped[:1] in "•◦▪●‣" and len(stripped) > 1:
        # Glyph and text in one span: split the span at the first text character.
        glyph_text = first.text[: first.text.index(stripped[0]) + 1]
        body = first.text[len(glyph_text) :]
        ratio = len(glyph_text) / max(len(first.text), 1)
        split_x = first.bbox[0] + (first.bbox[2] - first.bbox[0]) * ratio
        glyph = Span(
            glyph_text,
            first.font,
            first.size,
            first.color,
            first.flags,
            (first.bbox[0], first.bbox[1], split_x, first.bbox[3]),
            first.origin,
        )
        text = Span(
            body.lstrip(),
            first.font,
            first.size,
            first.color,
            first.flags,
            (split_x, first.bbox[1], first.bbox[2], first.bbox[3]),
            (split_x, first.origin[1]),
        )
        return glyph, [text, *row.spans[1:]]
    return None


def _is_heading(row: Row, body_size: float) -> bool:
    text = row.text
    letters = [c for c in text if c.isalpha()]
    if not letters or len(text) > 40:
        return False
    all_caps = all(c.isupper() for c in letters)
    return (row.size >= body_size + 1.5 and all_caps) or (all_caps and row.bold and len(text) <= 30)


SKILL_ROW = re.compile(r"^\s*([^:]{1,40}):\s*(.+)$")


def parse_layout(path: Path) -> ResumeLayout:
    doc = pymupdf.open(path)
    try:
        pages = [extract_rows(page) for page in doc]
        page_size = (doc[0].rect.width, doc[0].rect.height)
        page_count = doc.page_count
    finally:
        doc.close()

    all_rows = [r for rows in pages for r in rows]
    if not all_rows:
        raise ValueError(
            f"{path} has no extractable text (is it a scanned image?). ResumeFit needs a PDF "
            "exported from a document editor."
        )
    body_size = statistics.mode(round(s.size, 1) for r in all_rows for s in r.spans)
    right_margin = max(r.x1 for r in all_rows if abs(r.size - body_size) < 0.6)

    header: list[Row] = []
    sections: list[Section] = []
    bullet_count = skill_count = 0

    for page_no, rows in enumerate(pages):
        current_bullet: Bullet | None = None
        for row in rows:
            if _is_heading(row, body_size) and (sections or header):
                sections.append(Section(title=row.text.strip().title(), heading=row))
                current_bullet = None
                continue
            if not sections:
                header.append(row)
                continue
            section = sections[-1]

            glyph = _bullet_glyph(row)
            if glyph is not None:
                bullet_count += 1
                glyph_span, text_spans = glyph
                current_bullet = Bullet(
                    id=f"b{bullet_count}",
                    glyph=glyph_span,
                    rows=[Row(text_spans)],
                    page=page_no,
                )
                if not section.entries:
                    section.entries.append(Entry())
                section.entries[-1].bullets.append(current_bullet)
                continue

            if (
                current_bullet is not None
                and abs(row.x0 - current_bullet.text_x0) <= INDENT_TOLERANCE
                and abs(row.size - body_size) < 0.6
            ):
                current_bullet.rows.append(row)
                continue
            current_bullet = None

            skill = SKILL_ROW.match(row.text) if "skill" in section.title.lower() else None
            if skill is not None:
                skill_count += 1
                label_spans, value_spans = _split_label(row)
                section.skills.append(
                    SkillLine(
                        id=f"s{skill_count}",
                        label=skill.group(1).strip(),
                        values=[v.strip() for v in skill.group(2).split(",") if v.strip()],
                        label_spans=label_spans,
                        value_rows=[Row(value_spans)],
                        page=page_no,
                    )
                )
                continue
            if (
                section.skills
                and "skill" in section.title.lower()
                and abs(row.x0 - section.skills[-1].values_x0) <= INDENT_TOLERANCE
            ):
                # A skills line that wrapped onto the next row.
                last = section.skills[-1]
                last.value_rows.append(row)
                last.values += [v.strip() for v in row.text.split(",") if v.strip()]
                continue

            # Anything else starts or continues an entry heading (role, dates, subtitle).
            # A row starting in bold begins a new entry once the current one already has its
            # bold title row (e.g. two schools in Education, neither with bullets).
            entry = section.entries[-1] if section.entries else None
            starts_bold = row.spans[0].bold
            if (
                entry is None
                or entry.bullets
                or (starts_bold and any(r.spans[0].bold for r in entry.heading))
            ):
                section.entries.append(Entry())
            section.entries[-1].heading.append(row)

    return ResumeLayout(
        path=path,
        page_count=page_count,
        page_size=page_size,
        body_size=body_size,
        right_margin=right_margin,
        header=header,
        sections=sections,
    )


def _split_label(row: Row) -> tuple[list[Span], list[Span]]:
    """Split a "Label: values" row into the label spans and the value spans."""
    for i, span in enumerate(row.spans):
        if ":" in span.text:
            return row.spans[: i + 1], row.spans[i + 1 :]
    return [], row.spans
