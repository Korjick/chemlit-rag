"""Загрузка PDF: LiteParse + OCRia-nano на CPU -> Markdown -> фрагменты -> raw.documents, cleaned.chunks, features.

Разбор идёт на CPU: видеокарту занимает LLM, а OCRia-nano сделана для CPU (статья в 10 страниц — около 7 секунд).
В PDF с текстовым слоем OCR почти не нужен; он включается для сканов и картинок с текстом.
"""
import hashlib
import re
import time

from chemlit import config  # задаёт LITEPARSE_MODEL_DIR

CHUNK_CHARS = 1600  # как у фрагментов ChemLit-QA (до 2000 символов)
REFERENCES = re.compile(r"^#+\s*(references|bibliography|literature cited)\b", re.I | re.M)
INLINE_TAGS = re.compile(r"</?(sup|sub|b|i|em|strong)>", re.I)  # LC<sup>3</sup>-50 -> LC3-50, CO<sub>2</sub> -> CO2
IMAGES = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINKS = re.compile(r"\[([^\]]+)\]\(<?[^)>]*>?\)")


def normalize(text: str) -> str:
    """Как cleaned.normalize в SQL: пробельные символы схлопываются в один пробел."""
    return " ".join(text.split())


def clean(markdown: str) -> str:
    """Разметка, которая мешает поиску: без этого в «LC<sup>3</sup>-50» BM25 видит слова lc, sup, 3, а не lc3."""
    return LINKS.sub(r"\1", IMAGES.sub("", INLINE_TAGS.sub("", markdown)))


def parse_pdf(content: bytes) -> tuple[str, int]:
    from liteparse import LiteParse, models
    if not any(model.name == "ocria-nano" for model in models.list()):
        models.pull("ocria-nano", quiet=True)
    result = LiteParse(ocr_backend="ocria-nano", output_format="markdown").parse(content)
    return result.text, result.num_pages


def split(markdown: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Режет по абзацам, не разрывая их; список литературы отбрасывает."""
    body = clean(REFERENCES.split(markdown, maxsplit=1)[0])
    chunks, current = [], ""
    for paragraph in (normalize(p) for p in re.split(r"\n\s*\n", body)):
        if not paragraph:
            continue
        if current and len(current) + len(paragraph) + 1 > limit:
            chunks.append(current)
            current = ""
        while len(paragraph) > limit:  # очень длинный абзац или таблица
            chunks.append(paragraph[:limit])
            paragraph = paragraph[limit:]
        current = f"{current} {paragraph}".strip()
    if current:
        chunks.append(current)
    return [chunk for chunk in chunks if len(chunk) >= 200]


def ingest(connection, content: bytes, filename: str, embedder, embedding_model: str) -> dict:
    document_id = hashlib.md5(content).hexdigest()
    existing = connection.execute("SELECT pages, (SELECT count(*) FROM cleaned.chunks WHERE document_id = %s) "
                                  "FROM raw.documents WHERE document_id = %s", (document_id, document_id)).fetchone()
    if existing:
        return {"document_id": document_id, "filename": filename, "pages": existing[0], "chunks": existing[1],
                "parse_seconds": 0.0, "duplicate": True}
    started = time.monotonic()
    markdown, pages = parse_pdf(content)
    parse_seconds = time.monotonic() - started
    with connection.transaction():
        connection.execute("INSERT INTO raw.documents (document_id, filename, pages, markdown, parse_seconds) "
                           "VALUES (%s, %s, %s, %s, %s)", (document_id, filename, pages, markdown, parse_seconds))
        chunks = store_chunks(connection, document_id, markdown, embedder, embedding_model)
    return {"document_id": document_id, "filename": filename, "pages": pages, "chunks": chunks,
            "parse_seconds": round(parse_seconds, 2), "duplicate": False}


def store_chunks(connection, document_id: str, markdown: str, embedder, embedding_model: str) -> int:
    """raw.documents.markdown -> cleaned.chunks -> features.chunk_embeddings; старые фрагменты документа заменяются."""
    chunks = split(markdown)
    ids = [hashlib.md5(chunk.encode()).hexdigest() for chunk in chunks]
    vectors = embedder.encode(chunks, normalize_embeddings=True, batch_size=8) if chunks else []
    connection.execute("DELETE FROM cleaned.chunks WHERE document_id = %s", (document_id,))  # эмбеддинги — каскадом
    with connection.cursor() as cursor:
        cursor.executemany("INSERT INTO cleaned.chunks (chunk_id, text, n_chars, is_short, document_id) "
                           "VALUES (%s, %s, %s, false, %s) ON CONFLICT (chunk_id) DO NOTHING",
                           [(i, c, len(c), document_id) for i, c in zip(ids, chunks)])
        cursor.executemany("INSERT INTO features.chunk_embeddings (chunk_id, model, embedding) "
                           "VALUES (%s, %s, %s) ON CONFLICT (chunk_id) DO NOTHING",
                           [(i, embedding_model, v) for i, v in zip(ids, vectors)])
    return len(chunks)


def main():
    """uv run reindex — заново нарезать загруженные PDF из сохранённого Markdown (без повторного разбора)."""
    from sentence_transformers import SentenceTransformer
    from chemlit import db
    from chemlit.retrieval import EMBEDDING_MODEL
    embedder = SentenceTransformer(EMBEDDING_MODEL, device=config.EMBED_DEVICE, model_kwargs={"dtype": "bfloat16"})
    with db.connect() as connection:
        for document_id, filename, markdown in connection.execute(
                "SELECT document_id, filename, markdown FROM raw.documents ORDER BY uploaded_at").fetchall():
            with connection.transaction():
                print(filename, store_chunks(connection, document_id, markdown, embedder, EMBEDDING_MODEL), "chunks")
