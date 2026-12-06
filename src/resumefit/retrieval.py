"""Find the chunks most relevant to a query.

Three modes:
- vector:  semantic similarity of embeddings (exact cosine similarity over all chunks);
- keyword: SQLite FTS5 full-text search (porter stemming, BM25), matching ANY of the words;
- hybrid:  both lists merged with Reciprocal Rank Fusion (RRF), plus a third list of chunks
           tagged with skills/categories the query refers to (metadata match), e.g.
           "infrastructure as code" -> chunks of projects using Terraform.

RRF only looks at positions, not raw scores, so the very different score scales never need
to be normalised: score = sum(1 / (RRF_K + rank)).
"""

import re
import time
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from resumefit.experience.lookup import project_names, skill_lookup
from resumefit.llm import LLMProvider, LLMUnavailableError
from resumefit.store import Chunk, ChunkType, Store
from resumefit.tags import Tags, resolve_tags

RRF_K = 60
CANDIDATES = 20  # how many results each method contributes before fusion

# Words common in questions about experience but meaningless for matching
# ("What features have I built?" should not match "feature flags").
QUESTION_NOISE = {
    "anything",
    "built",
    "build",
    "building",
    "done",
    "experience",
    "feature",
    "features",
    "project",
    "projects",
    "something",
    "tell",
    "thing",
    "things",
    "time",
    "work",
    "worked",
    "working",
    "ever",
    "made",
    "make",
}

# PostgreSQL's English stop words, so keyword matching behaves like WorkStory's
# (FTS5 does not drop stop words itself).
STOP_WORDS = set(
    """
    i me my myself we our ours ourselves you your yours yourself yourselves he him his himself
    she her hers herself it its itself they them their theirs themselves what which who whom
    this that these those am is are was were be been being have has had having do does did
    doing a an the and but if or because as until while of at by for with about against
    between into through during before after above below to from up down in out on off over
    under again further then once here there when where why how all any both each few more
    most other some such no nor not only own same so than too very s t can will just don
    should now
    """.split()
)


class SearchMode(StrEnum):
    vector = "vector"
    keyword = "keyword"
    hybrid = "hybrid"


@dataclass
class SearchFilters:
    project_ids: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    chunk_types: list[ChunkType] = field(default_factory=list)


@dataclass
class SearchHit:
    chunk: Chunk
    project_name: str | None
    score: float
    vector_score: float | None = None  # cosine similarity
    vector_rank: int | None = None
    keyword_score: float | None = None  # -BM25
    keyword_rank: int | None = None
    tag_rank: int | None = None  # rank in the skill/category tag match list


@dataclass
class SearchResult:
    hits: list[SearchHit]
    mode: SearchMode  # the mode actually used (hybrid falls back to keyword)
    took_ms: float
    warning: str | None = None


def _filter(store: Store, filters: SearchFilters):
    """A predicate over chunks for the given filters."""
    skills: set[str] = set()
    if filters.skills:
        # Accept aliases ("Postgres") but filter on canonical names ("PostgreSQL").
        lookup = skill_lookup(store.require_experience())
        skills = {lookup.get(s.casefold(), s) for s in filters.skills}
    projects = set(filters.project_ids)
    categories = set(filters.categories)
    types = {t.value for t in filters.chunk_types}

    def keep(chunk: Chunk) -> bool:
        return (
            (not projects or chunk.project_id in projects)
            and (not types or chunk.chunk_type in types)
            and (not categories or bool(categories & set(chunk.categories)))
            and (not skills or bool(skills & set(chunk.skills)))
        )

    return keep


def vector_search(
    store: Store, llm: LLMProvider, query: str, filters: SearchFilters, limit: int
) -> list[tuple[Chunk, float]]:
    # Only embeddings from the current model are comparable with the query.
    ids, matrix = store.vectors(llm.embed_model)
    if not ids:
        return []
    query_vector = np.asarray(llm.embed([query], kind="query")[0], dtype=np.float32)
    query_vector /= np.linalg.norm(query_vector) or 1.0
    similarities = matrix @ query_vector
    chunks, keep = store.chunks(), _filter(store, filters)
    results = []
    # Exact search: sort every chunk, then filter, so filters never leave too few results.
    for index in np.argsort(-similarities, kind="stable"):
        chunk = chunks.get(ids[index])
        if chunk is not None and keep(chunk):
            results.append((chunk, float(similarities[index])))
            if len(results) == limit:
                break
    return results


def fts_query(query: str) -> str | None:
    """An FTS5 query matching ANY meaningful word of `query`, or None if there are none."""
    words = [
        w.strip(".-")
        for w in re.findall(r"[\w.+#-]+", query.lower())
        if w not in QUESTION_NOISE and w not in STOP_WORDS
    ]
    terms = list(dict.fromkeys(w for w in words if w))
    if not terms:
        return None
    # Quoted, so characters like "." or "-" are handled by the tokenizer, not the query syntax.
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)


def keyword_search(
    store: Store, query: str, filters: SearchFilters, limit: int
) -> list[tuple[Chunk, float]]:
    match = fts_query(query)
    if match is None:
        return []
    chunks, keep = store.chunks(), _filter(store, filters)
    results = []
    for chunk_id, score in store.keyword_search(match):
        chunk = chunks.get(chunk_id)
        if chunk is not None and keep(chunk):
            results.append((chunk, score))
            if len(results) == limit:
                break
    return results


# Order in which a project's chunks are returned by tag matching: the most informative first.
TAG_CHUNK_ORDER = [
    "skills",
    "overview",
    "contributions",
    "implementation",
    "decision",
    "challenge",
    "outcomes",
    "problem",
    "pull_request",
]
_TAG_ORDER = {t: i for i, t in enumerate(TAG_CHUNK_ORDER)}


def tag_search(store: Store, tags: Tags, filters: SearchFilters, limit: int) -> list[Chunk]:
    """Chunks tagged with the skills/categories the query refers to."""
    if not tags:
        return []
    keep = _filter(store, filters)
    matching = [
        c
        for c in store.chunks().values()
        if (tags.skills & set(c.skills) or tags.categories & set(c.categories)) and keep(c)
    ]
    matching.sort(key=lambda c: (_TAG_ORDER.get(c.chunk_type, 99), c.id))
    matching = matching[: limit * 3]
    # Interleave projects so one large project does not fill the whole list.
    by_project: dict[str | None, list[Chunk]] = {}
    for chunk in matching:
        by_project.setdefault(chunk.project_id, []).append(chunk)
    interleaved: list[Chunk] = []
    while len(interleaved) < limit and any(by_project.values()):
        for project_chunks in by_project.values():
            if project_chunks and len(interleaved) < limit:
                interleaved.append(project_chunks.pop(0))
    return interleaved


def search(
    store: Store,
    llm: LLMProvider,
    query: str,
    *,
    mode: SearchMode = SearchMode.hybrid,
    filters: SearchFilters | None = None,
    limit: int = 8,
) -> SearchResult:
    started = time.perf_counter()
    filters = filters or SearchFilters()
    data = store.require_experience()
    warning = None

    vector: list[tuple[Chunk, float]] = []
    keyword: list[tuple[Chunk, float]] = []

    if mode != SearchMode.keyword and not store.vectors(llm.embed_model)[0]:
        if mode == SearchMode.vector:
            raise LLMUnavailableError(
                f"No embeddings for {llm.embed_model} yet; run `resumefit embed`"
            )
        mode = SearchMode.keyword
        warning = "No embeddings yet, used keyword search only (run `resumefit embed`)"
    if mode in (SearchMode.vector, SearchMode.hybrid):
        try:
            vector = vector_search(store, llm, query, filters, CANDIDATES)
        except LLMUnavailableError as exc:
            if mode == SearchMode.vector:
                raise
            mode = SearchMode.keyword
            warning = f"Semantic search unavailable, used keyword search only ({exc})"
    tags = resolve_tags(data, query) if mode == SearchMode.hybrid else Tags()
    tagged: list[Chunk] = []
    if mode in (SearchMode.keyword, SearchMode.hybrid):
        # Mapped names ("Terraform" for "infrastructure as code") join the keyword query.
        expanded = " ".join([query, *tags.labels()]) if tags else query
        keyword = keyword_search(store, expanded, filters, CANDIDATES)
    if tags:
        tagged = tag_search(store, tags, filters, CANDIDATES)

    hits: dict[str, SearchHit] = {}

    def hit(chunk: Chunk) -> SearchHit:
        return hits.setdefault(chunk.id, SearchHit(chunk=chunk, project_name=None, score=0.0))

    for rank, (chunk, similarity) in enumerate(vector, start=1):
        h = hit(chunk)
        h.vector_score, h.vector_rank = similarity, rank
    for rank, (chunk, score) in enumerate(keyword, start=1):
        h = hit(chunk)
        h.keyword_score, h.keyword_rank = score, rank
    for rank, chunk in enumerate(tagged, start=1):
        hit(chunk).tag_rank = rank

    for h in hits.values():
        if mode == SearchMode.vector:
            h.score = h.vector_score or 0.0
        elif mode == SearchMode.keyword:
            h.score = h.keyword_score or 0.0
        else:
            ranks = (h.vector_rank, h.keyword_rank, h.tag_rank)
            h.score = sum(1 / (RRF_K + r) for r in ranks if r)

    ranked = sorted(hits.values(), key=lambda h: (-h.score, h.chunk.id))[:limit]
    names = project_names(data)
    for h in ranked:
        h.project_name = names.get(h.chunk.project_id or "")

    return SearchResult(
        hits=ranked,
        mode=mode,
        took_ms=round((time.perf_counter() - started) * 1000, 1),
        warning=warning,
    )
