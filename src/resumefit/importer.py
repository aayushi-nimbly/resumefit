"""Import an experience file into the local store.

Re-importing is safe and incremental: only chunks whose text changed are re-embedded.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

from resumefit.chunking import build_chunks
from resumefit.embedding import embed_pending
from resumefit.experience.checks import Issue
from resumefit.experience.validate import validate_file
from resumefit.llm import LLMProvider, LLMUnavailableError
from resumefit.store import Store

logger = logging.getLogger(__name__)


@dataclass
class ImportResult:
    ok: bool
    issues: list[Issue] = field(default_factory=list)
    projects: int = 0
    pull_requests: int = 0
    chunks: int = 0
    embedded: int = 0
    embedding_error: str | None = None


def import_file(store: Store, path: Path, llm: LLMProvider | None) -> ImportResult:
    """Validate and store `path`, then embed new chunks (skipped when `llm` is None).

    An invalid file changes nothing. If the model provider is down, the import still
    succeeds and embedding can be resumed later with `resumefit embed`.
    """
    validation = validate_file(path)
    if not validation.is_valid:
        return ImportResult(ok=False, issues=validation.issues)
    data = validation.data
    assert data is not None

    chunks = build_chunks(data)
    store.save_experience(data, source=str(path.resolve()))
    store.sync_chunks(chunks)
    store.conn.commit()

    result = ImportResult(
        ok=True,
        issues=validation.issues,
        projects=len(data.projects),
        pull_requests=len(data.pull_requests),
        chunks=len(chunks),
    )
    if llm is not None:
        try:
            result.embedded = embed_pending(store, llm)
        except LLMUnavailableError as exc:
            result.embedding_error = str(exc)
    return result
