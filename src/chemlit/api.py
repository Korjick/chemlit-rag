"""REST API и веб-интерфейс: поиск по фрагментам, ответ модели со ссылками, загрузка PDF, A/B base и LoRA.

Переменные окружения:
    MODEL_ID        модель для ответов (например Qwen/Qwen3.5-9B); пусто — работает только поиск
    ADAPTER         имя LoRA-адаптера в artifacts/adapters; пусто — только базовая модель
    AB_LORA_SHARE   доля сессий, которым отвечает LoRA при variant=auto (по умолчанию 0.5)
    EMBED_DEVICE, RERANK_DEVICE   устройства моделей поиска: cuda рядом с Qwen3.5-4B, cpu рядом с 9B
"""
import hashlib
import os
import random
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chemlit import config, db, documents
from chemlit.retrieval import EMBEDDING_MODEL, Retriever

STATIC = Path(__file__).parent / "static"
MAX_PDF_BYTES = 30 * 2**20
Method = Literal["bm25", "dense", "hybrid", "hybrid+rerank"]


class SearchRequest(BaseModel):
    question: str = Field(min_length=5, max_length=1000)
    k: int = Field(4, ge=1, le=10)
    method: Method = "hybrid+rerank"


class AskRequest(SearchRequest):
    variant: Literal["auto", "base", "lora"] = "auto"
    session_id: str | None = Field(None, max_length=100)


class Source(BaseModel):
    position: int
    chunk_id: str
    source: str
    text: str


class SearchResponse(BaseModel):
    sources: list[Source]
    search_ms: float


class AskResponse(SearchResponse):
    request_id: int
    answer: str
    citations: list[int]
    refused: bool
    variant: Literal["base", "lora"]
    model: str
    adapter: str | None
    generate_ms: float


class Feedback(BaseModel):
    request_id: int
    value: Literal[1, -1]


class Metrics:
    """Счётчики в формате Prometheus: число запросов и суммарное время по эндпоинтам и вариантам."""

    def __init__(self):
        self.count = defaultdict(int)
        self.seconds = defaultdict(float)

    def observe(self, endpoint: str, seconds: float, variant: str = ""):
        self.count[endpoint, variant] += 1
        self.seconds[endpoint, variant] += seconds

    def render(self) -> str:
        lines = ["# TYPE chemlit_requests_total counter", "# TYPE chemlit_request_seconds_sum counter"]
        for (endpoint, variant), count in sorted(self.count.items()):
            labels = f'endpoint="{endpoint}",variant="{variant}"'
            lines.append(f"chemlit_requests_total{{{labels}}} {count}")
            lines.append(f"chemlit_request_seconds_sum{{{labels}}} {self.seconds[endpoint, variant]:.3f}")
        return "\n".join(lines) + "\n"


def choose_variant(requested: str, session_id: str | None, has_adapter: bool, lora_share: float) -> str:
    """A/B: при auto сессия закрепляется за вариантом по хешу, чтобы пользователь видел одну модель."""
    if not has_adapter:
        if requested == "lora":
            raise HTTPException(400, "no LoRA adapter is loaded")
        return "base"
    if requested != "auto":
        return requested
    bucket = int(hashlib.md5(session_id.encode()).hexdigest(), 16) % 100 if session_id else random.randrange(100)
    return "lora" if bucket < lora_share * 100 else "base"


def create_app(retriever=None, generator=None, connection=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = app.state
        state.connection = connection or db.connect(autocommit=True)
        state.retriever = retriever or Retriever(state.connection)
        if retriever is None:  # загрузить модели поиска сразу, а не на первом запросе
            state.retriever.embedder, state.retriever.reranker, state.retriever.bm25_index
        state.generator = generator
        if generator is None and os.environ.get("MODEL_ID"):
            from chemlit.generate import Generator
            state.generator = Generator(os.environ["MODEL_ID"], os.environ.get("ADAPTER") or None)
            state.generator.answer("warm-up", ["warm-up"], max_new_tokens=2)  # Triton компилирует ядра здесь
        state.lora_share = float(os.environ.get("AB_LORA_SHARE", "0.5"))
        state.metrics = Metrics()
        yield
        if connection is None:
            state.connection.close()

    app = FastAPI(title="ChemLit RAG", version="0.1.0", lifespan=lifespan,
                  description="Ответы на вопросы по химической литературе со ссылками на источники")
    if (STATIC / "assets").is_dir():  # сборка Vue (web/, npm run build)
        app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")

    def sources(retriever, chunk_ids: list[str]) -> list[Source]:
        return [Source(position=n, chunk_id=chunk_id, source=retriever.sources.get(chunk_id, "ChemLit-QA"),
                       text=retriever.texts[chunk_id]) for n, chunk_id in enumerate(chunk_ids, 1)]

    @app.get("/", include_in_schema=False)
    def index():
        if not (STATIC / "index.html").exists():
            return PlainTextResponse("Интерфейс не собран: cd web && npm install && npm run build. API: /docs", 404)
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health(request: Request):
        state = request.app.state
        generator = state.generator
        return {"status": "ok", "chunks": len(state.retriever.ids),
                "model": generator.model_id if generator else None,
                "adapter": generator.adapter if generator else None,
                "lora_share": state.lora_share}

    @app.post("/search", response_model=SearchResponse)
    def search(body: SearchRequest, request: Request):
        state = request.app.state
        started = time.monotonic()
        found = state.retriever.search(body.question, k=body.k, method=body.method)
        seconds = time.monotonic() - started
        state.metrics.observe("search", seconds)
        return SearchResponse(sources=sources(state.retriever, found), search_ms=seconds * 1000)

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request):
        state = request.app.state
        generator = state.generator
        if generator is None:
            raise HTTPException(503, "no model is loaded: set MODEL_ID")
        variant = choose_variant(body.variant, body.session_id, bool(generator.adapter), state.lora_share)
        started = time.monotonic()
        found = state.retriever.search(body.question, k=body.k, method=body.method)
        search_ms = (time.monotonic() - started) * 1000
        result = generator.answer(body.question, [state.retriever.texts[c] for c in found],
                                  use_adapter=variant == "lora")
        generate_ms = result["seconds"] * 1000
        adapter = generator.adapter if variant == "lora" else None
        (request_id,) = state.connection.execute(
            "INSERT INTO serving.requests (session_id, variant, model, adapter, method, question, answer, chunk_ids, "
            "citations, refused, search_ms, generate_ms) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
            "RETURNING request_id",
            (body.session_id, variant, generator.model_id, adapter, body.method, body.question, result["answer"],
             found, result["citations"], result["refused"], search_ms, generate_ms)).fetchone()
        state.metrics.observe("ask", (search_ms + generate_ms) / 1000, variant)
        return AskResponse(request_id=request_id, answer=result["answer"], citations=result["citations"],
                           refused=result["refused"], variant=variant, model=generator.model_id, adapter=adapter,
                           sources=sources(state.retriever, found), search_ms=search_ms, generate_ms=generate_ms)

    @app.post("/feedback")
    def feedback(body: Feedback, request: Request):
        updated = request.app.state.connection.execute(
            "UPDATE serving.requests SET feedback = %s WHERE request_id = %s", (body.value, body.request_id))
        if updated.rowcount == 0:
            raise HTTPException(404, "request not found")
        return {"status": "ok"}

    @app.post("/documents")
    def upload(request: Request, file: UploadFile = File(...)):
        # обычная функция, а не async: разбор и эмбеддинги идут секунды, FastAPI выполнит её в пуле потоков
        content = file.file.read(MAX_PDF_BYTES + 1)
        if len(content) > MAX_PDF_BYTES:
            raise HTTPException(413, "PDF is larger than 30 MB")
        if not content.startswith(b"%PDF"):
            raise HTTPException(415, "only PDF files are accepted")
        state = request.app.state
        started = time.monotonic()
        result = documents.ingest(state.connection, content, file.filename or "document.pdf",
                                  state.retriever.embedder, EMBEDDING_MODEL)
        state.retriever.reload()
        state.metrics.observe("documents", time.monotonic() - started)
        return result

    @app.get("/documents")
    def list_documents(request: Request):
        rows = request.app.state.connection.execute(
            "SELECT d.document_id, d.filename, d.pages, count(c.chunk_id), d.uploaded_at FROM raw.documents d "
            "LEFT JOIN cleaned.chunks c USING (document_id) GROUP BY d.document_id ORDER BY d.uploaded_at DESC"
        ).fetchall()
        return [{"document_id": r[0], "filename": r[1], "pages": r[2], "chunks": r[3], "uploaded_at": r[4]}
                for r in rows]

    @app.delete("/documents/{document_id}")
    def delete_document(document_id: str, request: Request):
        """Удаляет PDF вместе с фрагментами и эмбеддингами (ON DELETE CASCADE) и перечитывает индекс поиска."""
        state = request.app.state
        deleted = state.connection.execute("DELETE FROM raw.documents WHERE document_id = %s", (document_id,))
        if deleted.rowcount == 0:
            raise HTTPException(404, "document not found")
        state.retriever.reload()
        return {"status": "deleted", "document_id": document_id}

    @app.get("/stats")
    def stats(request: Request):
        """Сводка A/B по журналу запросов: число ответов, задержка, отказы и оценки пользователей."""
        rows = request.app.state.connection.execute(
            "SELECT variant, count(*), avg(generate_ms), percentile_cont(0.95) WITHIN GROUP (ORDER BY generate_ms), "
            "avg(refused::int), avg((cardinality(citations) > 0)::int), count(feedback), "
            "avg((feedback = 1)::int) FILTER (WHERE feedback IS NOT NULL) "
            "FROM serving.requests GROUP BY variant ORDER BY variant").fetchall()
        keys = ["variant", "requests", "generate_ms_avg", "generate_ms_p95", "refusal_rate", "cited_rate",
                "feedback_count", "positive_feedback_rate"]
        return [dict(zip(keys, row)) for row in rows]

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics(request: Request):
        return request.app.state.metrics.render()

    return app


app = create_app()


def run():
    import uvicorn
    uvicorn.run("chemlit.api:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
