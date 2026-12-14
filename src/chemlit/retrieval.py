"""Поиск фрагментов: BM25 (baseline), векторный (pgvector), гибридный (RRF) и переранжирование кросс-энкодером.

uv run retrieval-eval   сравнение методов на тестовых вопросах: recall@k и MRR@10 по золотому фрагменту
"""
import json
import re
from functools import cached_property

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from chemlit import config, db

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RRF_K = 60
KS = (1, 3, 5, 10)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class Retriever:
    def __init__(self, connection=None, device: str | None = None):
        self.connection = connection or db.connect()
        self.device = device  # None — устройства из config (по умолчанию CPU: GPU занята LLM)
        self.reload()

    def reload(self):
        """Перечитывает фрагменты из cleaned.chunks, например после загрузки нового документа."""
        rows = self.connection.execute(
            "SELECT c.chunk_id, c.text, coalesce(d.filename, 'ChemLit-QA') FROM cleaned.chunks c "
            "LEFT JOIN raw.documents d USING (document_id) ORDER BY c.chunk_id").fetchall()
        self.ids = [chunk_id for chunk_id, _, _ in rows]
        self.texts = {chunk_id: text for chunk_id, text, _ in rows}
        self.sources = {chunk_id: source for chunk_id, _, source in rows}
        self.__dict__.pop("bm25_index", None)

    @cached_property
    def bm25_index(self) -> BM25Okapi:
        return BM25Okapi([tokenize(self.texts[chunk_id]) for chunk_id in self.ids])

    @cached_property
    def embedder(self):
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMBEDDING_MODEL, device=self.device or config.EMBED_DEVICE,
                                   model_kwargs={"dtype": "bfloat16"})

    @cached_property
    def reranker(self):
        from sentence_transformers import CrossEncoder
        return CrossEncoder(RERANKER_MODEL, device=self.device or config.RERANK_DEVICE,
                            model_kwargs={"dtype": "bfloat16"})

    def bm25(self, question: str, k: int) -> list[str]:
        scores = self.bm25_index.get_scores(tokenize(question))
        return [self.ids[i] for i in np.argsort(-scores)[:k]]

    def dense(self, question: str, k: int) -> list[str]:
        vector = self.embedder.encode(question, prompt_name="query", normalize_embeddings=True)
        rows = self.connection.execute(
            "SELECT chunk_id FROM features.chunk_embeddings WHERE model = %s ORDER BY embedding <=> %s LIMIT %s",
            (EMBEDDING_MODEL, vector, k)).fetchall()
        return [chunk_id for (chunk_id,) in rows]

    def hybrid(self, question: str, k: int, weight: float = 0.5, candidates: int = 50) -> list[str]:
        """Reciprocal Rank Fusion: weight — доля векторного поиска."""
        scores: dict[str, float] = {}
        for share, ranking in ((weight, self.dense(question, candidates)), (1 - weight, self.bm25(question, candidates))):
            for rank, chunk_id in enumerate(ranking):
                scores[chunk_id] = scores.get(chunk_id, 0) + share / (RRF_K + rank + 1)
        return sorted(scores, key=scores.get, reverse=True)[:k]

    def rerank(self, question: str, chunk_ids: list[str], k: int) -> list[str]:
        scores = self.reranker.predict([(question, self.texts[chunk_id]) for chunk_id in chunk_ids])
        return [chunk_ids[i] for i in np.argsort(-scores)[:k]]

    def search(self, question: str, k: int = 4, method: str = "hybrid+rerank", weight: float = 0.5) -> list[str]:
        if method == "bm25":
            return self.bm25(question, k)
        if method == "dense":
            return self.dense(question, k)
        if method == "hybrid":
            return self.hybrid(question, k, weight)
        if method == "hybrid+rerank":
            return self.rerank(question, self.hybrid(question, 20, weight), k)
        raise ValueError(f"unknown method {method}")


def metrics(rankings: list[list[str]], gold: list[str]) -> dict[str, float]:
    result = {f"recall@{k}": float(np.mean([g in r[:k] for r, g in zip(rankings, gold)])) for k in KS}
    result["mrr@10"] = float(np.mean([1 / (r.index(g) + 1) if g in r[:10] else 0 for r, g in zip(rankings, gold)]))
    return result


def evaluate():
    retriever = Retriever()
    questions = pd.read_sql("SELECT question_id, question, gold_chunk_id, difficulty FROM cleaned.questions "
                            "WHERE split = 'test' ORDER BY question_id", retriever.connection)
    runs = {"bm25": {"method": "bm25"}, "dense": {"method": "dense"},
            **{f"hybrid w={w}": {"method": "hybrid", "weight": w} for w in (0.3, 0.5, 0.7)},
            **{f"hybrid w={w} + rerank": {"method": "hybrid+rerank", "weight": w} for w in (0.5, 0.7)}}
    results, per_question = [], []
    for name, options in runs.items():
        rankings = [retriever.search(q, k=10, **options) for q in questions["question"]]
        results.append({"run": name, **metrics(rankings, list(questions["gold_chunk_id"]))})
        for difficulty in ("Easy", "Medium", "Hard"):
            mask = (questions["difficulty"] == difficulty).to_numpy()
            subset = metrics([r for r, m in zip(rankings, mask) if m], list(questions["gold_chunk_id"][mask]))
            per_question.append({"run": name, "difficulty": difficulty, "n": int(mask.sum()), **subset})
        print(results[-1])
    config.ARTIFACTS.mkdir(exist_ok=True)
    (config.ARTIFACTS / "retrieval.json").write_text(
        json.dumps({"overall": results, "by_difficulty": per_question}, indent=2), encoding="utf-8")
    print(pd.DataFrame(results).round(3).to_string(index=False))


def main():
    evaluate()


if __name__ == "__main__":
    main()
