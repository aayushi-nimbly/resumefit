"""Load a job description from pasted text, a file or a URL.

For URLs, most job boards (Greenhouse, Lever, Workday, LinkedIn public pages, ...) embed a
schema.org `JobPosting` as JSON-LD for search engines. That is used when present: it is clean
and complete. Otherwise the page's visible text is extracted. Pages that need a login or render
only with JavaScript fail with a clear message asking for the text instead.
"""

import hashlib
import html
import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import httpx

MIN_JD_CHARS = 200
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0 Safari/537.36"
)


class JDError(ValueError):
    """The job description could not be read."""


@dataclass
class JobDescription:
    text: str
    source: str  # "text", a file path or a URL
    title: str | None = None
    company: str | None = None

    @property
    def fingerprint(self) -> str:
        """Same JD -> same fingerprint, regardless of whitespace, case or punctuation."""
        words = re.findall(r"[a-z0-9+#]+", self.text.lower())
        return hashlib.sha256(" ".join(words).encode()).hexdigest()[:16]


def load_jd(value: str, client: httpx.Client | None = None) -> JobDescription:
    """`value` is a URL, a path to a text file, or the JD text itself."""
    if re.match(r"^https?://", value.strip()):
        return fetch_jd(value.strip(), client)
    path = Path(value)
    if len(value) < 500 and "\n" not in value and path.is_file():
        return _checked(JobDescription(path.read_text(encoding="utf-8"), str(path)))
    return _checked(JobDescription(value, "text"))


def _checked(jd: JobDescription) -> JobDescription:
    jd.text = _clean(jd.text)
    if len(jd.text) < MIN_JD_CHARS:
        raise JDError(
            f"The job description is only {len(jd.text)} characters; paste the full text."
        )
    return jd


def fetch_jd(url: str, client: httpx.Client | None = None) -> JobDescription:
    client = client or httpx.Client(
        timeout=20, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    )
    try:
        response = client.get(url)
    except httpx.HTTPError as exc:
        message = f"Couldn't open {url} ({exc}). Paste the job description text instead."
        raise JDError(message) from exc
    if response.status_code != 200:
        raise JDError(
            f"{url} answered {response.status_code}. The page may need a login; "
            "paste the job description text instead."
        )
    page = response.text
    posting = job_posting(page)
    if posting is not None:
        return _checked(posting_to_jd(posting, url))
    text = visible_text(page)
    if len(_clean(text)) < MIN_JD_CHARS:
        raise JDError(
            f"{url} has almost no readable text (it probably renders with JavaScript or needs "
            "a login). Paste the job description text instead."
        )
    title = re.search(r"<title[^>]*>(.*?)</title>", page, re.I | re.S)
    return _checked(
        JobDescription(text, url, title=html.unescape(title.group(1)).strip() if title else None)
    )


# ---------- JSON-LD JobPosting ----------


def job_posting(page: str) -> dict | None:
    for block in re.findall(
        r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', page, re.I | re.S
    ):
        try:
            data = json.loads(html.unescape(block.strip()))
        except json.JSONDecodeError:
            continue
        for item in _walk(data):
            kind = item.get("@type")
            if kind == "JobPosting" or (isinstance(kind, list) and "JobPosting" in kind):
                return item
    return None


def _walk(data):
    if isinstance(data, dict):
        yield data
        for value in data.values():
            yield from _walk(value)
    elif isinstance(data, list):
        for value in data:
            yield from _walk(value)


def posting_to_jd(posting: dict, url: str) -> JobDescription:
    company = posting.get("hiringOrganization")
    if isinstance(company, dict):
        company = company.get("name")
    parts = [posting.get("title"), visible_text(posting.get("description") or "")]
    for key in ("qualifications", "skills", "responsibilities", "experienceRequirements"):
        value = posting.get(key)
        if isinstance(value, str):
            parts.append(visible_text(value))
    text = "\n\n".join(p for p in parts if p)
    return JobDescription(text, url, title=posting.get("title"), company=company)


# ---------- HTML to text ----------


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "header", "form"}
    BLOCK = {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "ul"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skipping += 1
        elif tag in self.BLOCK:
            self.parts.append("\n- " if tag == "li" else "\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skipping:
            self.skipping -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skipping:
            self.parts.append(data)


def visible_text(markup: str) -> str:
    if "<" not in markup:
        return markup
    parser = _TextExtractor()
    parser.feed(markup)
    return "".join(parser.parts)


def _clean(text: str) -> str:
    lines = [re.sub(r"[ \t\xa0]+", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
