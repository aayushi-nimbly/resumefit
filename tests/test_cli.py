from resumefit.cli import main
from tests.conftest import SAMPLE


def test_validate_sample(capsys):
    assert main(["validate", str(SAMPLE)]) == 0
    assert "Valid" in capsys.readouterr().out


def test_import_then_status_and_search_without_embeddings(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RESUMEFIT_HOME", str(tmp_path))
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens here
    from resumefit.config import get_settings

    get_settings.cache_clear()
    try:
        assert main(["import", str(SAMPLE), "--no-embed"]) == 0
        assert main(["search", "webhook retries"]) == 0
        out = capsys.readouterr().out
        assert "Imported 6 projects" in out
        assert "keyword search" in out
        assert (tmp_path / "resumefit.db").exists()
    finally:
        get_settings.cache_clear()


def test_search_before_import_explains_what_to_do(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RESUMEFIT_HOME", str(tmp_path))
    from resumefit.config import get_settings

    get_settings.cache_clear()
    try:
        assert main(["search", "anything"]) == 1
        assert "resumefit import" in capsys.readouterr().out
    finally:
        get_settings.cache_clear()
