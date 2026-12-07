"""Replace bullet text inside the original PDF, keeping everything else byte-for-byte in place.

For each edited bullet:
1. the new text (markup with **bold**) is wrapped into lines with the matched fonts, using the
   same wrap width the original document used (inferred from its own line breaks);
2. the edit only goes ahead if it needs exactly as many lines as the original bullet, so
   nothing below it has to move;
3. the old text is removed with a true redaction (gone from the text layer, not covered up),
   limited to a thin band around each line's baseline so neighbouring lines are untouched;
4. the new text is written at the original baselines in the original size and colour.

`verify` then renders both versions and checks that no pixel outside the edited lines changed,
and that the text layer reads back as the new text (what ATS parsers see).
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf

from resumefit.resume.fonts import FontReport, StyleKey
from resumefit.resume.layout import Bullet, ResumeLayout, Run
from resumefit.resume.markup import Piece, parse_markup, plain, to_markup

# Band around the baseline used to remove a line's characters, as fractions of the font size.
# Wide enough to hit every glyph of the line, narrow enough to miss the lines above and below.
REDACT_TOP = 0.55
REDACT_BOTTOM = 0.15


class FitError(ValueError):
    """The new text cannot be written without moving other content."""


@dataclass
class Word:
    """A word between spaces. It may mix styles: "(**42/44**" is one word in two parts."""

    parts: list[Piece]

    @property
    def text(self) -> str:
        return "".join(p.text for p in self.parts)

    @property
    def bold(self) -> bool:
        """Style of the space before the word: that of its first part (as in the source)."""
        return self.parts[0].bold


@dataclass
class Line:
    words: list[Word]


@dataclass
class Edit:
    bullet: Bullet
    markup: str


@dataclass
class VerifyResult:
    changed_pixels_outside: int
    text_ok: dict[str, bool] = field(default_factory=dict)  # bullet id -> reads back correctly

    @property
    def ok(self) -> bool:
        return self.changed_pixels_outside == 0 and all(self.text_ok.values())


def bullet_markup(bullet: Bullet) -> str:
    return to_markup([Piece(r.text, r.bold) for r in bullet.runs()])


# ---------- measuring and wrapping ----------


class Typesetter:
    """Measures and wraps text in a bullet's styles."""

    def __init__(self, fonts: FontReport, regular: Run, bold: Run | None):
        self.size = regular.size
        self.color = regular.color
        self.keys = {False: StyleKey(_family(regular.font), False, regular.italic)}
        self.keys[True] = StyleKey(_family((bold or regular).font), True, regular.italic)
        self.fonts = {}
        self.spaces = {}
        for is_bold, key in self.keys.items():
            match = fonts.get(key)
            if match is not None:
                font = match.font()
                self.fonts[is_bold] = font
                self.spaces[is_bold] = (
                    match.space_width * self.size
                    if match.space_width is not None
                    else font.text_length(" ", fontsize=self.size)
                )

    def font(self, bold: bool) -> pymupdf.Font:
        if bold not in self.fonts:
            raise FitError(f"no matching font for {self.keys[bold]}; cannot write this style")
        return self.fonts[bold]

    def width(self, words: list[Word]) -> float:
        total = 0.0
        for i, word in enumerate(words):
            if i:
                total += self.space(word.bold)
            for part in word.parts:
                total += self.font(part.bold).text_length(part.text, fontsize=self.size)
        return total

    def space(self, bold: bool) -> float:
        """Width of the space before a word; it takes the word's style, as in the source."""
        self.font(bold)
        return self.spaces[bold]

    def missing_glyphs(self, words: list[Word]) -> set[str]:
        missing = set()
        for word in words:
            for part in word.parts:
                font = self.font(part.bold)
                missing |= {c for c in part.text if not font.has_glyph(ord(c))}
        return missing

    def wrap(self, words: list[Word], width: float) -> list[Line]:
        lines: list[Line] = []
        current: list[Word] = []
        for word in words:
            if current and self.width([*current, word]) > width:
                lines.append(Line(current))
                current = []
            current.append(word)
        if current:
            lines.append(Line(current))
        return lines


def _family(font_name: str) -> str:
    return re.sub(r"^[A-Z]{6}\+", "", font_name).strip()


def _split_words(pieces: list[Piece]) -> list[Word]:
    """Split styled pieces at whitespace; pieces that touch without a space join one word."""
    words: list[Word] = []
    open_word = False  # whether the last word may continue into the next piece
    for piece in pieces:
        tokens = re.split(r"(\s+)", piece.text)
        for token in tokens:
            if not token:
                continue
            if token.isspace():
                open_word = False
            elif open_word and words:
                words[-1].parts.append(Piece(token, piece.bold))
            else:
                words.append(Word([Piece(token, piece.bold)]))
                open_word = True
    return words


def to_words(markup: str) -> list[Word]:
    return _split_words(parse_markup(markup))


def bullet_typesetter(bullet: Bullet, fonts: FontReport) -> Typesetter:
    runs = bullet.runs()
    regular = next((r for r in runs if not r.bold), runs[0])
    bold = next((r for r in runs if r.bold), None)
    return Typesetter(fonts, regular, bold)


def original_lines(bullet: Bullet) -> list[list[Word]]:
    """The bullet's words, line by line, as they appear in the PDF."""
    return [_split_words([Piece(s.text, s.bold) for s in row.spans]) for row in bullet.rows]


def infer_wrap_width(layout: ResumeLayout, fonts: FontReport) -> float:
    """The width the original document wrapped bullet text at.

    Every wrapped line says: the line fits (width >= line), but adding the next word would
    not (width < line + space + next word). Intersecting those bounds over all bullets pins
    the width down closely; the middle of the interval is used.
    """
    low, high = 0.0, float("inf")
    for bullet in layout.bullets:
        try:
            setter = bullet_typesetter(bullet, fonts)
            lines = original_lines(bullet)
            for i, words in enumerate(lines):
                width = setter.width(words)
                low = max(low, width)
                if i + 1 < len(lines) and lines[i + 1]:
                    high = min(high, setter.width([*words, lines[i + 1][0]]))
        except FitError:
            continue
    if high == float("inf") or high <= low:
        return max(low, layout.right_margin - min(b.text_x0 for b in layout.bullets))
    return (low + high) / 2


# ---------- writing ----------


def text_right_edge(layout: ResumeLayout, fonts: FontReport) -> float:
    """The x where the document wraps body text (bullets and skill rows share it)."""
    return min(b.text_x0 for b in layout.bullets) + infer_wrap_width(layout, fonts)


def plan_lines(edit: Edit, fonts: FontReport, right_edge: float) -> tuple[Typesetter, list[Line]]:
    """Wrap the new text between the row's text start and `right_edge` (where the document
    wraps text)."""
    setter = bullet_typesetter(edit.bullet, fonts)
    words = to_words(edit.markup)
    if not words:
        raise FitError("new text is empty")
    missing = setter.missing_glyphs(words)
    if missing:
        raise FitError(f"font has no glyphs for: {''.join(sorted(missing))}")
    lines = setter.wrap(words, right_edge - edit.bullet.text_x0)
    if len(lines) != edit.bullet.line_count:
        raise FitError(
            f"needs {len(lines)} line(s), the original has {edit.bullet.line_count}; "
            + ("shorten it" if len(lines) > edit.bullet.line_count else "lengthen it")
        )
    return setter, lines


def _color(value: int) -> tuple[float, float, float]:
    return ((value >> 16 & 255) / 255, (value >> 8 & 255) / 255, (value & 255) / 255)


def redaction_rects(bullet: Bullet, right: float) -> list[pymupdf.Rect]:
    rects = []
    for row in bullet.rows:
        size = row.size
        rects.append(
            pymupdf.Rect(
                bullet.text_x0 - 0.5,
                row.baseline - REDACT_TOP * size,
                right,
                row.baseline - REDACT_BOTTOM * size,
            )
        )
    return rects


def edit_area(bullet: Bullet, right: float) -> pymupdf.Rect:
    """Everything an edit may touch: the bullet's lines from its text start to the margin."""
    x0, y0, _, y1 = bullet.bbox
    return pymupdf.Rect(x0 - 1, y0 - 1, right + 1, y1 + 1)


def apply_edits(
    layout: ResumeLayout, edits: list[Edit], fonts: FontReport, out: Path
) -> list[pymupdf.Rect]:
    """Write `edits` into a copy of the resume at `out`. Returns the areas that changed.

    Every edit is checked before anything is written, so either all edits apply or none do.
    """
    right_edge = text_right_edge(layout, fonts)
    right = right_edge + 2
    planned = [(edit, *plan_lines(edit, fonts, right_edge)) for edit in edits]

    doc = pymupdf.open(layout.path)
    try:
        by_page: dict[int, list] = {}
        for item in planned:
            by_page.setdefault(item[0].bullet.page, []).append(item)
        areas = []
        for page_no, items in by_page.items():
            page = doc[page_no]
            for edit, _, _ in items:
                for rect in redaction_rects(edit.bullet, right):
                    page.add_redact_annot(rect, fill=False)
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                text=pymupdf.PDF_REDACT_TEXT_REMOVE,
            )
            for edit, setter, lines in items:
                writer = pymupdf.TextWriter(page.rect)
                for line, row in zip(lines, edit.bullet.rows, strict=True):
                    x = edit.bullet.text_x0
                    for i, word in enumerate(line.words):
                        if i:
                            # Write the space so text extraction keeps word boundaries, but
                            # advance by the width the source document uses.
                            font = setter.font(word.bold)
                            writer.append((x, row.baseline), " ", font=font, fontsize=setter.size)
                            x += setter.space(word.bold)
                        for part in word.parts:
                            font = setter.font(part.bold)
                            writer.append(
                                (x, row.baseline), part.text, font=font, fontsize=setter.size
                            )
                            x += font.text_length(part.text, fontsize=setter.size)
                writer.write_text(page, color=_color(setter.color))
                areas.append(edit_area(edit.bullet, right))
        doc.subset_fonts()
        doc.save(out, garbage=3, deflate=True)
    finally:
        doc.close()
    return areas


# ---------- verification ----------


def _render(path: Path, page_no: int, dpi: int) -> np.ndarray:
    doc = pymupdf.open(path)
    try:
        pix = doc[page_no].get_pixmap(dpi=dpi, alpha=False)
        return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    finally:
        doc.close()


def verify(
    original: Path,
    edited: Path,
    edits: list[Edit],
    areas: list[pymupdf.Rect],
    dpi: int = 150,
) -> VerifyResult:
    pages = {e.bullet.page for e in edits} or {0}
    changed = 0
    for page_no in pages:
        before, after = _render(original, page_no, dpi), _render(edited, page_no, dpi)
        if before.shape != after.shape:
            return VerifyResult(changed_pixels_outside=before.size)
        diff = np.any(before != after, axis=2)
        scale = dpi / 72
        for rect in areas:
            x0, y0 = int(rect.x0 * scale) - 1, int(rect.y0 * scale) - 1
            x1, y1 = int(rect.x1 * scale) + 2, int(rect.y1 * scale) + 2
            diff[max(y0, 0) : y1, max(x0, 0) : x1] = False
        changed += int(diff.sum())

    result = VerifyResult(changed_pixels_outside=changed)
    doc = pymupdf.open(edited)
    try:
        for edit in edits:
            text = text_at_rows(doc[edit.bullet.page], edit.bullet)
            result.text_ok[edit.bullet.id] = _norm(text) == _norm(plain(edit.markup))
    finally:
        doc.close()
    return result


def text_at_rows(page: pymupdf.Page, bullet: Bullet) -> str:
    """The text on a bullet's baselines, right of its glyph, in reading order."""
    lines = []
    for row in bullet.rows:
        chars = []
        for block in page.get_text("rawdict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    for c in span["chars"]:
                        x, y = c["origin"]
                        if abs(y - row.baseline) < 1 and x >= bullet.text_x0 - 1:
                            chars.append((x, c["c"]))
        lines.append("".join(c for _, c in sorted(chars)))
    return " ".join(lines)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
