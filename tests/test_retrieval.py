import pytest

from resumefit.retrieval import SearchFilters, SearchMode, fts_query, search
from resumefit.store import ChunkType, Store
from resumefit.tags import resolve_tags, tagged_project_ids
from tests.fakes import FakeLLM


def projects(result) -> list[str | None]:
    return [h.chunk.project_id for h in result.hits]


@pytest.mark.parametrize("mode", list(SearchMode))
def test_each_mode_finds_the_relevant_project(loaded: Store, llm: FakeLLM, mode):
    result = search(loaded, llm, "webhook delivery retries", mode=mode)
    assert result.mode == mode
    assert "proj-webhook-delivery" in projects(result)[:3]


def test_hybrid_combines_ranks_with_rrf(loaded: Store, llm: FakeLLM):
    result = search(loaded, llm, "PostgreSQL migration")
    top = result.hits[0]
    assert top.vector_rank or top.keyword_rank
    assert top.score == pytest.approx(
        sum(1 / (60 + r) for r in (top.vector_rank, top.keyword_rank, top.tag_rank) if r)
    )
    assert top.project_name


def test_filters_apply_to_every_mode(loaded: Store, llm: FakeLLM):
    filters = SearchFilters(project_ids=["proj-carrier-rates-service"])
    for mode in SearchMode:
        result = search(loaded, llm, "database migration", mode=mode, filters=filters)
        assert set(projects(result)) <= {"proj-carrier-rates-service"}


def test_skill_filter_accepts_aliases(loaded: Store, llm: FakeLLM):
    result = search(loaded, llm, "migration", filters=SearchFilters(skills=["Postgres"]))
    assert result.hits
    assert all("PostgreSQL" in h.chunk.skills for h in result.hits)


def test_chunk_type_filter(loaded: Store, llm: FakeLLM):
    filters = SearchFilters(chunk_types=[ChunkType.decision])
    result = search(loaded, llm, "why did I choose", filters=filters)
    assert result.hits and all(h.chunk.chunk_type == "decision" for h in result.hits)


def test_hybrid_falls_back_to_keyword_when_model_is_down(loaded: Store):
    class DownLLM(FakeLLM):
        def embed(self, texts, *, kind):
            from resumefit.llm import LLMUnavailableError

            raise LLMUnavailableError("down")

    result = search(loaded, DownLLM(), "webhook retries")
    assert result.mode == SearchMode.keyword
    assert result.warning and "keyword" in result.warning
    assert result.hits


def test_fts_query_drops_stop_words_and_noise():
    assert fts_query("Have I worked on the projects?") is None
    assert fts_query("Have I used Node.js and C#?") == '"used" OR "node.js" OR "c#"'
    assert fts_query('say "hi"') == '"say" OR "hi"'


def test_keyword_search_handles_punctuation(loaded: Store, llm: FakeLLM):
    result = search(loaded, llm, "Node.js", mode=SearchMode.keyword)
    assert "proj-carrier-rates-service" in projects(result)


def test_vocabulary_maps_jd_terms_to_skills(loaded: Store):
    tags = resolve_tags(loaded.require_experience(), "Experience with generative AI and Postgres")
    assert "AI & GenAI" in tags.categories
    assert "PostgreSQL" in tags.skills


def test_discussed_skills_do_not_count_as_used(loaded: Store):
    data = loaded.require_experience()
    tags = resolve_tags(data, "Kafka")
    assert tags.skills == {"Kafka"}
    assert "proj-webhook-delivery" not in tagged_project_ids(data, tags)


def test_short_skill_names_match_case_exactly(loaded: Store):
    data = loaded.require_experience()
    assert "TypeScript" in resolve_tags(data, "Strong TS skills").skills
    assert "TypeScript" not in resolve_tags(data, "ts").skills
