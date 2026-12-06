import json

from resumefit.importer import import_file
from resumefit.store import Store
from tests.conftest import SAMPLE
from tests.fakes import FakeLLM


def test_import_stores_experience_and_embeds_every_chunk(loaded: Store, llm: FakeLLM):
    data = loaded.require_experience()
    assert len(data.projects) == 6
    status = loaded.embedding_status(llm.embed_model)
    assert status.total == len(loaded.chunks()) > 0
    assert status.pending == 0


def test_reimport_only_embeds_changed_chunks(loaded: Store, sample_raw, tmp_path):
    sample_raw["projects"][0]["summary"] = "A rewritten summary about zero-downtime cutover."
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(sample_raw), encoding="utf-8")

    llm = FakeLLM()
    result = import_file(loaded, changed, llm)

    assert result.ok
    project_id = sample_raw["projects"][0]["id"]
    assert result.embedded == 1  # only the overview chunk of the edited project
    assert llm.embedded[0][1].startswith(f"{sample_raw['projects'][0]['name']} — Overview")
    assert loaded.chunks()[f"{project_id}:overview"].content.count("zero-downtime cutover")


def test_invalid_file_changes_nothing(loaded: Store, sample_raw, tmp_path):
    before = set(loaded.chunks())
    sample_raw["projects"][0]["categories"] = ["Not A Category"]
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(sample_raw), encoding="utf-8")

    result = import_file(loaded, broken, FakeLLM())

    assert not result.ok
    assert any("unknown category" in i.message for i in result.issues)
    assert set(loaded.chunks()) == before


def test_removed_records_drop_their_chunks(loaded: Store, sample_raw, tmp_path):
    pr = sample_raw["pull_requests"].pop()
    for project in sample_raw["projects"]:
        if pr["id"] in project["pr_ids"]:
            project["pr_ids"].remove(pr["id"])
            for decision in project["decisions"]:
                if pr["id"] in decision["pr_ids"]:
                    decision["pr_ids"].remove(pr["id"])
    smaller = tmp_path / "smaller.json"
    smaller.write_text(json.dumps(sample_raw), encoding="utf-8")

    assert import_file(loaded, smaller, FakeLLM()).ok
    assert f"pr:{pr['id']}" not in loaded.chunks()
    assert loaded.keyword_search(f'"{pr["title"].split()[0]}"') is not None


def test_import_succeeds_when_model_is_down(store: Store):
    class DownLLM(FakeLLM):
        def embed(self, texts, *, kind):
            from resumefit.llm import LLMUnavailableError

            raise LLMUnavailableError("connection refused")

    result = import_file(store, SAMPLE, DownLLM())

    assert result.ok
    assert result.embedding_error == "connection refused"
    assert store.embedding_status("fake-embed").embedded == 0


def test_data_survives_reopening(tmp_path, llm: FakeLLM):
    path = tmp_path / "rf.db"
    with Store(path) as store:
        assert import_file(store, SAMPLE, llm).ok
    with Store(path) as store:
        assert store.require_experience().metadata.owner_name
        ids, matrix = store.vectors(llm.embed_model)
        assert len(ids) == matrix.shape[0] == len(store.chunks())
