"""Find full fonts that match the text styles of a resume PDF.

PDFs usually embed fonts as subsets. Browsers (Chrome's "Save as PDF") go further: the subset
has no character map at all, so new text cannot be typed with it. To write new text, each style
in the PDF (family + bold + italic) is matched to a full font file:

1. candidates: font files whose family name matches the PDF's font name, from the ResumeFit
   fonts folder, the system font folders, or Google Fonts (downloaded on request);
2. calibration: the widths of the resume's own text are measured with each candidate (and, for
   variable fonts, at each weight and optical size). The PDF records exactly how wide every
   span is, so the right font reproduces those widths almost exactly;
3. a style is only usable when the best candidate's mean error is within `MAX_MEAN_ERROR`.
   Otherwise edits in that style are refused rather than written in a lookalike font.
"""

import io
import logging
import re
import statistics
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pymupdf
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

from resumefit.resume.layout import Span

logger = logging.getLogger(__name__)

MAX_MEAN_ERROR = 0.25  # points per span
MIN_SAMPLES = 3
GOOD_ENOUGH = 0.05  # stop searching once a candidate is this close
FONT_SUFFIXES = {".ttf", ".otf"}

SYSTEM_FONT_DIRS = [
    Path.home() / "Library" / "Fonts",
    Path("/Library/Fonts"),
    Path("/System/Library/Fonts"),
    Path("/System/Library/Fonts/Supplemental"),
    Path.home() / ".fonts",
    Path.home() / ".local" / "share" / "fonts",
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path("C:/Windows/Fonts"),
]


@dataclass(frozen=True)
class StyleKey:
    family: str  # the PDF font name without its subset prefix
    bold: bool
    italic: bool

    @classmethod
    def of(cls, span: Span) -> "StyleKey":
        return cls(clean_font_name(span.font), span.bold, span.italic)

    def __str__(self) -> str:
        style = " ".join(
            x for x in ("Bold" if self.bold else "", "Italic" if self.italic else "") if x
        )
        return f"{self.family} {style or 'Regular'}"


@dataclass
class MatchedFont:
    key: StyleKey
    source: Path
    location: dict[str, float]  # variable font axis values; empty for static fonts
    mean_error: float
    max_error: float
    samples: int
    buffer: bytes = field(repr=False)
    # Width of a space as the PDF actually lays it out. Can differ from the font's own space
    # (browsers keep spaces inside bold text at the regular width, for example).
    space_width: float | None = None  # in em (multiply by the font size)

    def font(self) -> pymupdf.Font:
        return pymupdf.Font(fontbuffer=self.buffer)

    @property
    def usable(self) -> bool:
        return self.mean_error <= MAX_MEAN_ERROR


@dataclass
class FontReport:
    matched: dict[StyleKey, MatchedFont]
    unmatched: dict[StyleKey, str]  # style -> why no font was found

    def get(self, key: StyleKey) -> MatchedFont | None:
        match = self.matched.get(key)
        return match if match is not None and match.usable else None


def clean_font_name(name: str) -> str:
    """'JKARWK+NunitoSans-Bold' -> 'NunitoSans-Bold' (drop the subset prefix)."""
    return re.sub(r"^[A-Z]{6}\+", "", name).strip()


def _squash(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _family_names(font: TTFont) -> set[str]:
    names = set()
    for record in font["name"].names:
        if record.nameID in (1, 4, 6, 16):
            try:
                names.add(record.toUnicode())
            except UnicodeDecodeError:
                continue
    return names


def _is_variable(font: TTFont) -> bool:
    return "fvar" in font


def _is_italic(font: TTFont) -> bool:
    return bool(font["head"].macStyle & 0b10) or "italic" in " ".join(_family_names(font)).lower()


def font_dirs(home: Path) -> list[Path]:
    return [home / "fonts", *SYSTEM_FONT_DIRS]


def find_candidates(family: str, dirs: list[Path]) -> list[Path]:
    """Font files whose family name is a prefix of the PDF font name (or the other way)."""
    target = _squash(family)
    found = []
    for folder in dirs:
        if not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            if path.suffix.lower() not in FONT_SUFFIXES:
                continue
            # Cheap filter on the file name before opening the font.
            stem = _squash(path.stem.split("[")[0].split("-")[0])
            if not stem or not (target.startswith(stem) or stem.startswith(target[: len(stem)])):
                continue
            try:
                names = {_squash(n) for n in _family_names(TTFont(path, lazy=True))}
            except Exception:  # unreadable or unsupported font file
                continue
            if any(n and (target.startswith(n) or n.startswith(target)) for n in names):
                found.append(path)
    return found


def _instances(
    font_path: Path, size: float, bold: bool
) -> Iterator[tuple[dict[str, float], bytes]]:
    """(axis location, font bytes) to try for one style, most likely first."""
    base = TTFont(font_path)
    if not _is_variable(base):
        buffer = io.BytesIO()
        base.save(buffer)
        yield {}, buffer.getvalue()
        return
    axes = {a.axisTag: a for a in base["fvar"].axes}
    locations: list[dict[str, float]] = []
    weights = [700, 600, 800, 500, 900] if bold else [400, 300, 500, 200, 600]
    opsz_values = [None]
    if "opsz" in axes:
        a = axes["opsz"]
        # Browsers set the optical size to the font size in CSS pixels.
        px = min(max(size * 4 / 3, a.minValue), a.maxValue)
        opsz_values = list(dict.fromkeys([round(px, 1), a.defaultValue, a.minValue, a.maxValue]))
    for opsz in opsz_values:
        for weight in weights:
            if "wght" in axes and not axes["wght"].minValue <= weight <= axes["wght"].maxValue:
                continue
            location: dict[str, float] = {}
            if "wght" in axes:
                location["wght"] = weight
            if opsz is not None:
                location["opsz"] = opsz
            locations.append(location)
    for location in locations:
        font = TTFont(font_path)
        # Pin every axis: the ones we search, the rest at their defaults.
        full = {tag: location.get(tag, axis.defaultValue) for tag, axis in axes.items()}
        instantiateVariableFont(font, full, inplace=True)
        buffer = io.BytesIO()
        font.save(buffer)
        yield location, buffer.getvalue()


def measured_space(font: pymupdf.Font, spans: list[Span]) -> float | None:
    """Median space width (in em) implied by spans that contain inner spaces."""
    widths = []
    for s in spans:
        inner = s.text.strip()
        spaces = s.text.count(" ")
        if spaces == 0 or len(inner) < 3:
            continue
        glyphs = font.text_length(s.text.replace(" ", ""), fontsize=s.size)
        widths.append((s.bbox[2] - s.bbox[0] - glyphs) / spaces / s.size)
    return statistics.median(widths) if len(widths) >= MIN_SAMPLES else None


def _errors(font: pymupdf.Font, spans: list[Span], space: float | None = None) -> list[float]:
    errors = []
    for s in spans:
        width = font.text_length(s.text.replace(" ", ""), fontsize=s.size)
        own_space = font.text_length(" ", fontsize=s.size)
        width += s.text.count(" ") * (space * s.size if space is not None else own_space)
        errors.append(abs(width - (s.bbox[2] - s.bbox[0])))
    return errors


def calibration_spans(spans: list[Span]) -> list[Span]:
    """Spans good for measuring: some text, no leading/trailing spaces (their width depends on
    the neighbouring style)."""
    good = [s for s in spans if len(s.text) >= 3 and s.text == s.text.strip()]
    return good if len(good) >= MIN_SAMPLES else [s for s in spans if s.text.strip()]


def match_fonts(spans: list[Span], dirs: list[Path]) -> FontReport:
    by_style: dict[StyleKey, list[Span]] = {}
    for span in spans:
        if span.text.strip():
            by_style.setdefault(StyleKey.of(span), []).append(span)

    matched: dict[StyleKey, MatchedFont] = {}
    unmatched: dict[StyleKey, str] = {}
    candidates_by_family: dict[str, list[Path]] = {}
    for key, style_spans in by_style.items():
        if key.family not in candidates_by_family:
            candidates_by_family[key.family] = find_candidates(key.family, dirs)
        candidates = candidates_by_family[key.family]
        if not candidates:
            unmatched[key] = "no font file found for this family"
            continue
        # Measure at the style's most common size (a large name in the same style may come
        # from a heavier weight of the family).
        size = statistics.mode(round(s.size, 1) for s in style_spans)
        sample = calibration_spans([s for s in style_spans if abs(s.size - size) < 0.1])
        best: MatchedFont | None = None
        for path in candidates:
            try:
                is_italic = _is_italic(TTFont(path, lazy=True))
            except Exception:
                continue
            if is_italic != key.italic:
                continue
            for location, buffer in _instances(path, size, key.bold):
                errors = _errors(pymupdf.Font(fontbuffer=buffer), sample)
                mean = statistics.fmean(errors)
                if best is None or mean < best.mean_error:
                    best = MatchedFont(key, path, location, mean, max(errors), len(errors), buffer)
                if mean < GOOD_ENOUGH:
                    break
            if best is not None and best.mean_error < GOOD_ENOUGH:
                break
        if best is None:
            unmatched[key] = "no candidate font with this style (italic/upright)"
        else:
            font = best.font()
            best.space_width = measured_space(font, style_spans)
            # Spans with spaces measured with the PDF's own space width.
            spaced = [s for s in style_spans if " " in s.text.strip() and abs(s.size - size) < 0.1]
            if spaced and best.space_width is not None:
                errors = _errors(font, spaced, best.space_width)
                best.max_error = max(best.max_error, max(errors))
            matched[key] = best
            if not best.usable:
                unmatched[key] = (
                    f"closest font ({best.source.name}) is off by {best.mean_error:.2f} pt "
                    "per span on average"
                )
    return FontReport(matched, unmatched)


# ---------- Google Fonts ----------

GOOGLE_FONTS_API = "https://api.github.com/repos/google/fonts/contents"
LICENSE_DIRS = ("ofl", "apache", "ufl")


def fetch_google_font(family: str, dest: Path, client: httpx.Client | None = None) -> list[Path]:
    """Download a family's font files from the Google Fonts repository into `dest`.

    The PDF name may carry extra words ("Nunito Sans 12pt ExtraLight"), so shorter prefixes
    are tried until a family folder exists.
    """
    client = client or httpx.Client(timeout=60, follow_redirects=True)
    words = re.sub(r"([a-z])([A-Z])", r"\1 \2", family).replace("-", " ").split()
    for end in range(len(words), 0, -1):
        folder = _squash("".join(words[:end]))
        for licence in LICENSE_DIRS:
            response = client.get(f"{GOOGLE_FONTS_API}/{licence}/{folder}")
            if response.status_code != 200:
                continue
            files = [
                f
                for f in response.json()
                if f["type"] == "file" and Path(f["name"]).suffix.lower() in FONT_SUFFIXES
            ]
            if not files:
                continue
            dest.mkdir(parents=True, exist_ok=True)
            saved = []
            for f in files:
                target = dest / f["name"]
                if not target.exists():
                    data = client.get(f["download_url"])
                    data.raise_for_status()
                    target.write_bytes(data.content)
                saved.append(target)
            return saved
    return []


if sys.platform == "win32":  # pragma: no cover
    SYSTEM_FONT_DIRS.append(Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts")
