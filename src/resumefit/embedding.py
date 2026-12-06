"""Fill in embeddings for chunks that don't have one yet (or were embedded by another model).

Work is committed batch by batch, so an interrupted run loses at most one batch and the
next run continues where it stopped.
"""

import logging

from resumefit.llm import LLMProvider
from resumefit.store import Store

logger = logging.getLogger(__name__)

BATCH_SIZE = 32


def embed_pending(store: Store, llm: LLMProvider, *, batch_size: int = BATCH_SIZE) -> int:
    """Embed every pending chunk. Returns how many were embedded.

    Raises LLMUnavailableError if the model provider fails; chunks embedded before the
    failure are kept.
    """
    done = 0
    while True:
        batch = store.pending_embeddings(llm.embed_model, batch_size)
        if not batch:
            break
        vectors = llm.embed([f"{row['title']}\n{row['content']}" for row in batch], kind="document")
        for row, vector in zip(batch, vectors, strict=True):
            store.save_embedding(row["id"], row["content_hash"], vector, llm.embed_model)
        store.conn.commit()
        done += len(batch)
        logger.info("Embedded %s chunks (%s so far)", len(batch), done)
    return done
