"""What the in-page editor needs: the page without its editable text, and where that text goes.

The browser shows each page as an image with every editable line (bullets, skills rows)
removed, then lays live, editable text over it at the same position, in the same font files
ResumeFit matched for the PDF, at the same size, colour and line spacing. It looks like the
document, but you type into it.
"""

import statistics
from dataclasses import dataclass, field

import pymupdf

from resumefit.resume.document import Resume
from resumefit.resume.fonts import MatchedFont
from resumefit.resume.layout import Bullet
from resumefit.resume.writer import FitError, bullet_markup, bullet_typesetter, redaction_rects

PAGE_DPI = 192  # rendered at 2x for a sharp page on high-density screens


@dataclass
class EditorModel:
    pages: list[dict]
    fonts: dict[str, MatchedFont]  # font id -> font served to the browser
    blocks: list[dict]
    line_pitch: float
    images: list[bytes] = field(default_factory=list, repr=False)

    def to_json(self, session_id: str) -> dict:
        return {
            "pages": [
                {**page, "image_url": f"/api/tailor/{session_id}/editor/page/{i}.png"}
                for i, page in enumerate(self.pages)
            ],
            "fonts": [
                {
                    "id": font_id,
                    "url": f"/api/tailor/{session_id}/editor/font/{font_id}.ttf",
                    "bold": match.key.bold,
                    "italic": match.key.italic,
                }
                for font_id, match in self.fonts.items()
            ],
            "line_pitch": self.line_pitch,
            "blocks": self.blocks,
        }


def _css_color(value: int) -> str:
    return f"#{value:06x}"


def _line_pitch(blocks: list[Bullet], fallback: float) -> float:
    steps = [
        b.rows[i + 1].baseline - b.rows[i].baseline for b in blocks for i in range(len(b.rows) - 1)
    ]
    return round(statistics.median(steps), 3) if steps else round(fallback * 1.25, 3)


def build_editor(resume: Resume) -> EditorModel:
    right_edge = resume.right_edge
    blocks = [b for b in resume.blocks() if not resume.editable_styles(b)]
    fonts: dict[str, MatchedFont] = {}
    font_ids: dict[int, str] = {}

    def font_id(match: MatchedFont) -> str:
        if id(match) not in font_ids:
            font_ids[id(match)] = f"f{len(font_ids)}"
            fonts[font_ids[id(match)]] = match
        return font_ids[id(match)]

    out = []
    editable = []
    for block in blocks:
        try:
            setter = bullet_typesetter(block, resume.fonts)
            regular = resume.fonts.get(setter.keys[False])
            bold = resume.fonts.get(setter.keys[True]) or regular
            if regular is None:
                continue
            own_space = {
                is_bold: setter.font(is_bold).text_length(" ", fontsize=setter.size)
                for is_bold in setter.fonts
            }
        except FitError:
            continue
        editable.append(block)
        out.append(
            {
                "id": block.id,
                "kind": "skills" if block.id.startswith("s") else "bullet",
                "page": block.page,
                "x": round(block.text_x0, 3),
                "baseline": round(block.rows[0].baseline, 3),
                "width": round(right_edge - block.text_x0, 3),
                "lines": block.line_count,
                "size": round(setter.size, 3),
                "color": _css_color(setter.color),
                "font": font_id(regular),
                "bold_font": font_id(bold),
                # How much wider the document's spaces are than the font's own (the browser
                # adds this as word-spacing, so lines wrap exactly as in the PDF).
                "word_spacing": {
                    "regular": round(setter.space(False) - own_space[False], 4),
                    "bold": round(setter.space(True) - own_space[True], 4)
                    if True in setter.fonts
                    else 0.0,
                },
                "markup": bullet_markup(block),
            }
        )

    doc = pymupdf.open(resume.layout.path)
    try:
        pages, images = [], []
        for page_no, page in enumerate(doc):
            for block in editable:
                if block.page == page_no:
                    for rect in redaction_rects(block, right_edge + 2):
                        page.add_redact_annot(rect, fill=False)
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                text=pymupdf.PDF_REDACT_TEXT_REMOVE,
            )
            pages.append({"width": page.rect.width, "height": page.rect.height})
            images.append(page.get_pixmap(dpi=PAGE_DPI, alpha=False).tobytes("png"))
    finally:
        doc.close()
    return EditorModel(
        pages=pages,
        fonts=fonts,
        blocks=out,
        line_pitch=_line_pitch(editable, resume.layout.body_size),
        images=images,
    )


def page_png(model: EditorModel, page: int) -> bytes:
    return model.images[page]


def font_bytes(model: EditorModel, font_id: str) -> bytes:
    return model.fonts[font_id].buffer
