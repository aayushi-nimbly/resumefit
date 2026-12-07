import json
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from resumefit.config import Settings
from resumefit.importer import import_file
from resumefit.store import Store
from resumefit.web.app import create_app
from tests.conftest import SAMPLE
from tests.fakes import FakeLLM
from tests.resume_fixture import FONTS, build_resume
from tests.test_tailor import JD_TEXT, PROFILE, llm_for


@pytest.fixture
def client(tmp_path: Path, monkeypatch) -> TestClient:
    home = tmp_path / "home"
    (home / "fonts").mkdir(parents=True)
    for font in FONTS.glob("*.ttf"):
        (home / "fonts" / font.name).write_bytes(font.read_bytes())
    build_resume(home / "resume.pdf")
    settings = Settings(resumefit_home=home, ollama_url="http://127.0.0.1:9")
    with Store(settings.db_path) as store:
        assert import_file(store, SAMPLE, FakeLLM()).ok
    fake = llm_for(PROFILE)
    fake.embed_model = "fake-embed"
    monkeypatch.setattr("resumefit.web.app.get_llm", lambda settings=None: fake)
    monkeypatch.chdir(tmp_path)
    return TestClient(create_app(settings))


def test_index_and_status(client: TestClient):
    assert "ResumeFit" in client.get("/").text
    status = client.get("/api/status").json()
    assert status["experience"]["projects"] == 6
    assert status["resume"]["exists"]


def test_resume_info_and_preview(client: TestClient):
    info = client.get("/api/resume").json()
    assert [s["title"] for s in info["sections"]] == ["Skills", "Experience", "Education"]
    assert all(f["usable"] for f in info["fonts"])
    preview = client.get("/api/resume/preview.png")
    assert preview.headers["content-type"] == "image/png"


def test_upload_rejects_non_pdf(client: TestClient):
    response = client.post("/api/resume", files={"file": ("x.pdf", b"hello", "application/pdf")})
    assert response.status_code == 400


def test_tailor_create_reuse_and_delete(client: TestClient):
    jd = JD_TEXT * 2
    analysed = client.post("/api/tailor", json={"jd": jd}).json()
    assert analysed["profile"]["category"] == "Backend"
    assert analysed["reuse"] is None
    indexes = [e["index"] for e in analysed["plan"]["edits"]]
    assert indexes

    done = client.post(f"/api/tailor/{analysed['id']}/finish", json={"accepted": indexes})
    assert done.status_code == 200, done.text
    entry = done.json()["entry"]
    assert entry["category"] == "Backend" and entry["edits"] == len(indexes)

    again = client.post("/api/tailor", json={"jd": jd}).json()
    assert again["exact"] and again["reuse"]["entry"]["id"] == entry["id"]

    library = client.get("/api/library").json()
    assert [e["id"] for e in library] == [entry["id"]]
    assert client.get(entry["pdf_url"]).headers["content-type"] == "application/pdf"
    assert client.get(entry["preview_url"]).status_code == 200
    detail = client.get(f"/api/library/{entry['id']}").json()
    assert detail["changes"][0]["after"]

    assert client.delete(f"/api/library/{entry['id']}").status_code == 200
    assert client.get("/api/library").json() == []


def test_tailor_errors_are_readable(client: TestClient):
    response = client.post("/api/tailor", json={"jd": "too short"})
    assert response.status_code == 400
    assert "paste the full text" in response.json()["detail"]
    expired = client.post("/api/tailor/nope/finish", json={"accepted": []})
    assert expired.status_code == 404


@pytest.fixture
def fresh_client(tmp_path: Path, monkeypatch) -> TestClient:
    """A first-time user: nothing imported, no resume."""
    home = tmp_path / "home"
    (home / "fonts").mkdir(parents=True)
    for font in FONTS.glob("*.ttf"):
        (home / "fonts" / font.name).write_bytes(font.read_bytes())
    settings = Settings(resumefit_home=home)
    fake = llm_for(PROFILE)
    monkeypatch.setattr("resumefit.web.app.get_llm", lambda settings=None: fake)
    monkeypatch.chdir(tmp_path)
    return TestClient(create_app(settings))


def test_first_run_setup_through_uploads(fresh_client: TestClient, tmp_path: Path):
    status = fresh_client.get("/api/status").json()
    assert status["experience"] is None and not status["resume"]["exists"]
    assert fresh_client.get("/api/resume").status_code == 404

    pdf = build_resume(tmp_path / "mine.pdf").read_bytes()
    uploaded = fresh_client.post("/api/resume", files={"file": ("cv.pdf", pdf, "application/pdf")})
    assert uploaded.status_code == 200, uploaded.text
    assert uploaded.json()["sections"]

    imported = fresh_client.post(
        "/api/experience",
        files={"file": ("exp.json", SAMPLE.read_bytes(), "application/json")},
    )
    assert imported.status_code == 200, imported.text
    assert imported.json()["projects"] == 6

    status = fresh_client.get("/api/status").json()
    assert status["experience"]["projects"] == 6 and status["resume"]["exists"]
    # The search index is built in the background after the import.
    assert status["embeddings"]["embedded"] == status["embeddings"]["total"] > 0


def test_invalid_experience_lists_errors_and_imports_nothing(fresh_client: TestClient):
    broken = json.loads(SAMPLE.read_text())
    broken["projects"][0]["categories"] = ["Not A Category"]
    response = fresh_client.post(
        "/api/experience",
        files={"file": ("exp.json", json.dumps(broken).encode(), "application/json")},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "nothing was imported" in detail["message"]
    assert any("unknown category" in e for e in detail["errors"])
    assert fresh_client.get("/api/status").json()["experience"] is None

    not_json = fresh_client.post(
        "/api/experience", files={"file": ("x.json", b"{oops", "application/json")}
    )
    assert not_json.status_code == 400


def test_scanned_pdf_upload_changes_nothing(fresh_client: TestClient, tmp_path: Path):
    path = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    doc.new_page().draw_rect(pymupdf.Rect(50, 50, 200, 200), fill=(0, 0, 0))
    doc.save(path)
    response = fresh_client.post(
        "/api/resume", files={"file": ("scan.pdf", path.read_bytes(), "application/pdf")}
    )
    assert response.status_code == 400
    assert "no extractable text" in response.json()["detail"]
    assert not fresh_client.get("/api/status").json()["resume"]["exists"]
