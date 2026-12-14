"""Тесты API: поиск, модель и база подменены, поэтому GPU и PostgreSQL не нужны."""
import pytest
from fastapi.testclient import TestClient

from chemlit import api


class FakeRetriever:
    def __init__(self):
        self.ids = ["c1", "c2", "c3"]
        self.texts = {"c1": "Metakaolin reacts with portlandite.", "c2": "Limestone forms carboaluminates.",
                      "c3": "Unrelated text."}
        self.sources = {"c1": "ChemLit-QA", "c2": "paper.pdf", "c3": "ChemLit-QA"}
        self.reloaded = 0
        self.embedder = object()

    def search(self, question, k, method):
        return self.ids[:k]

    def reload(self):
        self.reloaded += 1


class FakeGenerator:
    model_id = "Qwen/Qwen3.5-9B"

    def __init__(self, adapter="Qwen3.5-9B-r16"):
        self.adapter = adapter
        self.calls = []

    def answer(self, question, documents, use_adapter=True):
        self.calls.append(use_adapter)
        return {"answer": "It forms carboaluminates [2].", "citations": [2], "refused": False, "seconds": 0.5}


class Result:
    def __init__(self, rows=(), rowcount=1):
        self.rows, self.rowcount = list(rows), rowcount

    def fetchone(self):
        return self.rows[0]

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self):
        self.queries = []

    def execute(self, query, params=None):
        self.queries.append((query, params))
        if query.startswith("INSERT INTO serving.requests"):
            return Result([(len(self.queries),)])
        if query.startswith("DELETE FROM raw.documents"):
            return Result(rowcount=0 if params[0] == "missing" else 1)
        if query.startswith("UPDATE serving.requests"):
            return Result(rowcount=0 if params[1] == 404 else 1)
        if "FROM serving.requests GROUP BY variant" in query:
            return Result([("lora", 3, 900.0, 1500.0, 0.0, 1.0, 2, 0.5)])
        return Result([])


@pytest.fixture
def make_client():
    def make(generator=None):
        app = api.create_app(FakeRetriever(), generator, FakeConnection())
        return TestClient(app)
    return make


def test_health_without_model(make_client):
    with make_client() as client:
        body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] == 3 and body["model"] is None


def test_search_returns_numbered_sources(make_client):
    with make_client() as client:
        response = client.post("/search", json={"question": "What does limestone form?", "k": 2})
    assert response.status_code == 200
    sources = response.json()["sources"]
    assert [s["position"] for s in sources] == [1, 2] and sources[1]["source"] == "paper.pdf"


@pytest.mark.parametrize("body", [
    {"question": "hi"},                                   # слишком короткий
    {"question": "What does limestone form?", "k": 50},   # k больше 10
    {"question": "What does limestone form?", "method": "magic"},
])
def test_search_validation(make_client, body):
    with make_client() as client:
        assert client.post("/search", json=body).status_code == 422


def test_ask_without_model_is_unavailable(make_client):
    with make_client() as client:
        assert client.post("/ask", json={"question": "What does limestone form?"}).status_code == 503


def test_ask_logs_request_and_uses_requested_variant(make_client):
    generator = FakeGenerator()
    with make_client(generator) as client:
        body = client.post("/ask", json={"question": "What does limestone form?", "variant": "base"}).json()
        connection = client.app.state.connection
    assert body["variant"] == "base" and body["adapter"] is None and body["citations"] == [2]
    assert generator.calls == [False]
    insert = [params for query, params in connection.queries if query.startswith("INSERT INTO serving.requests")]
    assert insert and insert[0][1] == "base"


def test_ask_lora_without_adapter_is_rejected(make_client):
    with make_client(FakeGenerator(adapter=None)) as client:
        response = client.post("/ask", json={"question": "What does limestone form?", "variant": "lora"})
    assert response.status_code == 400


def test_ab_assignment_is_stable_per_session():
    variants = {api.choose_variant("auto", "session-42", True, 0.5) for _ in range(10)}
    assert len(variants) == 1
    assert api.choose_variant("auto", "s", True, 0.0) == "base"
    assert api.choose_variant("auto", "s", True, 1.0) == "lora"
    assert api.choose_variant("auto", None, False, 1.0) == "base"


def test_feedback(make_client):
    with make_client(FakeGenerator()) as client:
        assert client.post("/feedback", json={"request_id": 1, "value": 1}).status_code == 200
        assert client.post("/feedback", json={"request_id": 404, "value": -1}).status_code == 404
        assert client.post("/feedback", json={"request_id": 1, "value": 5}).status_code == 422


def test_upload_rejects_non_pdf(make_client):
    with make_client() as client:
        response = client.post("/documents", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 415


def test_upload_pdf_reloads_retriever(make_client, monkeypatch):
    monkeypatch.setattr(api.documents, "ingest", lambda connection, content, filename, embedder, model: {
        "document_id": "d1", "filename": filename, "pages": 1, "chunks": 2, "parse_seconds": 0.1,
        "duplicate": False})
    with make_client() as client:
        response = client.post("/documents", files={"file": ("paper.pdf", b"%PDF-1.7 ...", "application/pdf")})
        reloaded = client.app.state.retriever.reloaded
    assert response.status_code == 200 and response.json()["chunks"] == 2 and reloaded == 1


def test_delete_document_reloads_retriever(make_client):
    with make_client() as client:
        deleted = client.delete("/documents/d1")
        missing = client.delete("/documents/missing")
        reloaded = client.app.state.retriever.reloaded
    assert deleted.status_code == 200 and deleted.json()["document_id"] == "d1"
    assert missing.status_code == 404 and reloaded == 1


def test_stats_and_metrics(make_client):
    with make_client(FakeGenerator()) as client:
        client.post("/ask", json={"question": "What does limestone form?", "variant": "lora"})
        stats = client.get("/stats").json()
        metrics = client.get("/metrics").text
    assert stats[0]["variant"] == "lora" and stats[0]["requests"] == 3
    assert 'chemlit_requests_total{endpoint="ask",variant="lora"} 1' in metrics


@pytest.mark.skipif(not (api.STATIC / "index.html").exists(), reason="интерфейс не собран (npm run build)")
def test_index_page(make_client):
    with make_client() as client:
        response = client.get("/")
    assert response.status_code == 200 and "ChemLit RAG" in response.text
