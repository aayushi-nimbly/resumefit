"""Bullet text with inline styles, as simple markup: `Built **Smart Insights**, a live ...`.

The LLM edits bullets in this form, so bold phrases survive a rewrite; the writer turns it back
into styled runs. Only bold is marked up: it's the only inline style resumes commonly use.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Piece:
    text: str
    bold: bool


def to_markup(pieces: list[Piece]) -> str:
    out = ""
    for piece in pieces:
        if not piece.bold:
            out += piece.text
            continue
        # Keep spaces outside the markers: " **Smart Insights**" not "** Smart Insights**".
        lead = piece.text[: len(piece.text) - len(piece.text.lstrip())]
        trail = piece.text[len(piece.text.rstrip()) :]
        core = piece.text.strip()
        out += f"{lead}**{core}**{trail}" if core else piece.text
    return re.sub(r"\s+", " ", out).strip()


def parse_markup(text: str) -> list[Piece]:
    """'a **b** c' -> [Piece('a ', False), Piece('b', True), Piece(' c', False)].

    Unbalanced markers are treated as literal text.
    """
    parts = re.split(r"\*\*(.+?)\*\*", text)
    pieces = []
    for i, part in enumerate(parts):
        if part:
            pieces.append(Piece(part, bold=i % 2 == 1))
    return pieces


def plain(text: str) -> str:
    return "".join(p.text for p in parse_markup(text))
