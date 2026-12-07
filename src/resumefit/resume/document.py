"""A resume PDF ready for editing: its layout, matched fonts and wrap width."""

from dataclasses import dataclass
from pathlib import Path

from resumefit.resume.fonts import FontReport, StyleKey, match_fonts
from resumefit.resume.layout import Bullet, ResumeLayout, parse_layout
from resumefit.resume.writer import (
    Edit,
    FitError,
    VerifyResult,
    apply_edits,
    bullet_markup,
    infer_wrap_width,
    plan_lines,
    verify,
)


@dataclass
class EditOutcome:
    path: Path
    verification: VerifyResult


@dataclass
class Resume:
    layout: ResumeLayout
    fonts: FontReport
    wrap_width: float

    @classmethod
    def open(cls, path: Path, font_dirs: list[Path]) -> "Resume":
        layout = parse_layout(path)
        spans = [s for r in layout.header for s in r.spans]
        for section in layout.sections:
            for entry in section.entries:
                spans += [s for r in entry.heading for s in r.spans]
                spans += [s for b in entry.bullets for r in b.rows for s in r.spans]
            for skill in section.skills:
                spans += skill.label_spans + [s for r in skill.value_rows for s in r.spans]
        fonts = match_fonts(spans, font_dirs)
        return cls(layout, fonts, infer_wrap_width(layout, fonts))

    @property
    def right_edge(self) -> float:
        return min(b.text_x0 for b in self.layout.bullets) + self.wrap_width

    def blocks(self) -> list[Bullet]:
        """Everything editable: bullets, and skill rows (their values) as `s1`, `s2`, ..."""
        return self.layout.bullets + [k.as_bullet() for k in self.layout.skills]

    def bullet(self, bullet_id: str) -> Bullet:
        for bullet in self.blocks():
            if bullet.id == bullet_id:
                return bullet
        raise KeyError(f"no bullet or skill row '{bullet_id}' (see `resumefit inspect`)")

    def markup(self, bullet_id: str) -> str:
        return bullet_markup(self.bullet(bullet_id))

    def editable_styles(self, bullet: Bullet) -> list[StyleKey]:
        """Styles a bullet uses that have no usable font (empty when it can be edited)."""
        keys = {StyleKey.of(s) for r in bullet.rows for s in r.spans if s.text.strip()}
        return sorted((k for k in keys if self.fonts.get(k) is None), key=str)

    def check(self, edit: Edit) -> str | None:
        """Why an edit cannot be applied, or None if it fits."""
        try:
            plan_lines(edit, self.fonts, self.right_edge)
        except FitError as exc:
            return str(exc)
        return None

    def apply(self, edits: list[Edit], out: Path) -> EditOutcome:
        out.parent.mkdir(parents=True, exist_ok=True)
        areas = apply_edits(self.layout, edits, self.fonts, out)
        return EditOutcome(out, verify(self.layout.path, out, edits, areas))
