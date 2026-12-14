"""ETL: CSV ChemLit-QA -> raw -> cleaned (SQL-функция) -> features (эмбеддинги фрагментов).

uv run etl              всё целиком
uv run etl --no-embed   без эмбеддингов (им нужен GPU или несколько минут CPU)
"""
import argparse

from chemlit import config, data, db

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RAW_COLUMNS = {
    "ID": "id", "chunk": "chunk", "Reasoning_type": "reasoning_type", "Question": "question", "Answer": "answer",
    "Difficulty": "difficulty", "Context": "context", "A_start_end": "a_start_end", "Cluster_labels": "cluster_labels",
    "Keywords": "keywords", "Chemistry_Relevance": "chemistry_relevance",
    "Answer Relevancy Scores_gpt-4o": "answer_relevancy", "Faithfulness Scores_gpt-4o": "faithfulness",
    "Hallucination Scores_gpt-4o": "hallucination", "Question Faithfulness Scores_gpt-4o": "question_faithfulness",
    "SE_penalized": "se_penalized",
}


def load_raw(connection):
    data.download()
    connection.execute("TRUNCATE raw.chemlit_qa, raw.similar_chunks")
    for split in config.SPLITS:
        frame = data.load(split)
        rows = frame.rename(columns=RAW_COLUMNS)
        rows["split"] = split
        rows["similar_chunks"] = frame["similar_chunks"].map(repr)
        columns = [*RAW_COLUMNS.values(), "split", "similar_chunks"]
        records = rows[columns].astype(object).where(rows[columns].notna(), None).itertuples(index=False)
        with connection.cursor() as cursor:
            cursor.executemany(f"INSERT INTO raw.chemlit_qa ({', '.join(columns)}) "
                               f"VALUES ({', '.join(['%s'] * len(columns))}) ON CONFLICT DO NOTHING", list(records))
            cursor.executemany("INSERT INTO raw.similar_chunks VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                               [(row.ID, split, position, chunk)
                                for row in frame.itertuples() for position, chunk in enumerate(row.similar_chunks)])
        print(f"raw {split}: {len(frame)} questions")


def embed(connection, batch_size: int = 16):
    from sentence_transformers import SentenceTransformer
    pending = connection.execute(
        "SELECT chunk_id, text FROM cleaned.chunks c WHERE NOT EXISTS "
        "(SELECT 1 FROM features.chunk_embeddings e WHERE e.chunk_id = c.chunk_id AND e.model = %s)",
        (EMBEDDING_MODEL,)).fetchall()
    if not pending:
        print("features: all chunks are embedded")
        return
    model = SentenceTransformer(EMBEDDING_MODEL, device=config.EMBED_DEVICE, model_kwargs={"dtype": "bfloat16"})
    vectors = model.encode([text for _, text in pending], batch_size=batch_size, normalize_embeddings=True,
                           show_progress_bar=True)
    with connection.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO features.chunk_embeddings (chunk_id, model, embedding) VALUES (%s, %s, %s) "
            "ON CONFLICT (chunk_id) DO UPDATE SET model = excluded.model, embedding = excluded.embedding",
            [(chunk_id, EMBEDDING_MODEL, vector) for (chunk_id, _), vector in zip(pending, vectors)])
    print(f"features: {len(pending)} chunks embedded with {EMBEDDING_MODEL}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-embed", action="store_true")
    args = parser.parse_args()
    with db.connect() as connection:
        load_raw(connection)
        chunks, questions = connection.execute("SELECT * FROM cleaned.refresh()").fetchone()
        print(f"cleaned: {chunks} chunks, {questions} questions")
        connection.commit()
        if not args.no_embed:
            embed(connection)


if __name__ == "__main__":
    main()
