"""Build a small synthetic resume PDF (fictional content) for tests."""

from pathlib import Path

import pymupdf

FONTS = Path(__file__).parent / "fixtures" / "fonts"
REGULAR = FONTS / "NunitoSans-Regular.ttf"
BOLD = FONTS / "NunitoSans-Bold.ttf"

SIZE = 9.5
LEFT, BULLET_X, TEXT_X, WRAP = 50.0, 54.0, 62.0, 400.0
LEADING = 12.0

BULLETS = [
    "Built a **webhook delivery service** with retries and a dead-letter queue, handling "
    "**2M events/day** for partner integrations across several regions",
    "Cut search latency by **60%** by moving queries to PostgreSQL indexes",
    "Migrated tracking data from MongoDB to **PostgreSQL** with zero downtime (**(12 services)**) "
    "and dual writes during the cutover window",
]


def _words(markup: str) -> list[tuple[str, bool]]:
    from resumefit.resume.markup import parse_markup

    words: list[tuple[str, bool]] = []
    for piece in parse_markup(markup):
        words += [(w, piece.bold) for w in piece.text.split()]
    return words


def build_resume(path: Path) -> Path:
    regular, bold = pymupdf.Font(fontfile=str(REGULAR)), pymupdf.Font(fontfile=str(BOLD))
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_font(fontname="NSR", fontfile=str(REGULAR))
    page.insert_font(fontname="NSB", fontfile=str(BOLD))

    def text(x, y, s, is_bold=False, size=SIZE):
        page.insert_text((x, y), s, fontname="NSB" if is_bold else "NSR", fontsize=size)

    y = 60.0
    text(LEFT, y, "ALEX MORGAN", True, 20)
    y += 30
    text(LEFT, y, "SKILLS", True, 11)
    y += 16
    text(LEFT, y, "Languages:", True)
    text(130, y, "Python, TypeScript, SQL")
    y += LEADING
    text(LEFT, y, "Databases:", True)
    text(130, y, "PostgreSQL, MongoDB, Redis")
    y += 20
    text(LEFT, y, "EXPERIENCE", True, 11)
    y += 16
    text(LEFT, y, "Acme Logistics", True)
    date = "2023 - Present"
    text(TEXT_X + WRAP - bold.text_length(date, fontsize=SIZE), y, date, True)
    y += LEADING
    text(LEFT, y, "Software Engineer")
    y += LEADING

    for markup in BULLETS:
        text(BULLET_X, y, "•")
        x, line_width = TEXT_X, 0.0
        for i, (word, is_bold) in enumerate(_words(markup)):
            font = bold if is_bold else regular
            piece = (" " if i and line_width else "") + word
            width = font.text_length(piece, fontsize=SIZE)
            if line_width and line_width + width > WRAP:
                y += LEADING
                x, line_width = TEXT_X, 0.0
                piece, width = word, font.text_length(word, fontsize=SIZE)
            text(x, y, piece, is_bold)
            x += width
            line_width += width
        y += LEADING

    y += 8
    text(LEFT, y, "EDUCATION", True, 11)
    y += 16
    text(LEFT, y, "State University", True)
    y += LEADING
    text(LEFT, y, "BSc Computer Science")
    doc.subset_fonts()
    doc.save(path)
    doc.close()
    return path
