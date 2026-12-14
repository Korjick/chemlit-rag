"""Подбор гиперпараметров поиска с кросс-валидацией и проверкой на test.

Гиперпараметры каждого метода выбираются по MRR@10 на 5 фолдах train-вопросов ChemLit-QA (676 вопросов):
в каждом фолде лучшая настройка ищется на 4 частях и оценивается на отложенной. Затем настройка,
лучшая на всём train, проверяется на 197 тестовых вопросах.

Сетки:
- BM25: k1, b;
- векторный: с инструкцией запроса Qwen3-Embedding (prompt_name="query") или без неё;
- гибридный (RRF): доля векторного поиска w и константа RRF k;
- гибридный + реранкер: w и число кандидатов, которые получает кросс-энкодер.

Ранжирования для всех вопросов считаются один раз (эмбеддинги и оценки реранкера — на GPU),
после чего перебор сетки и фолды стоят доли секунды.

uv run retrieval-cv     → artifacts/retrieval_cv.json
"""
import itertools
import json

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from chemlit import config, evaluate
from chemlit.retrieval import KS, RRF_K, Retriever, tokenize

DEPTH = 50  # кандидатов от каждого метода, как в Retriever.hybrid
FOLDS = 5
SEED = 42
GRIDS = {
    "bm25": [{"k1": k1, "b": b} for k1, b in itertools.product((0.9, 1.2, 1.5, 2.0), (0.5, 0.75, 0.9))],
    "dense": [{"prompt": "query"}, {"prompt": None}],
    "hybrid": [{"weight": w, "rrf_k": k} for w, k in itertools.product((0.2, 0.3, 0.4, 0.5, 0.6, 0.7), (10, 30, 60))],
    "hybrid+rerank": [{"weight": w, "candidates": c} for w, c in itertools.product((0.3, 0.5, 0.7), (10, 20, 30, 50))],
}
DEFAULTS = {"bm25": {"k1": 1.5, "b": 0.75}, "dense": {"prompt": "query"},
            "hybrid": {"weight": 0.5, "rrf_k": RRF_K}, "hybrid+rerank": {"weight": 0.5, "candidates": 20}}


def fuse(dense: list[str], bm25: list[str], weight: float, rrf_k: int = RRF_K) -> list[str]:
    """Reciprocal Rank Fusion двух ранжирований, weight — доля векторного поиска."""
    scores: dict[str, float] = {}
    for share, ranking in ((weight, dense), (1 - weight, bm25)):
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0) + share / (rrf_k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def reciprocal_ranks(rankings: list[list[str]], gold: list[str]) -> np.ndarray:
    return np.array([1 / (r.index(g) + 1) if g in r[:10] else 0.0 for r, g in zip(rankings, gold)])


def hits(rankings: list[list[str]], gold: list[str], k: int) -> np.ndarray:
    return np.array([g in r[:k] for r, g in zip(rankings, gold)])


def cross_validate(scores: dict[str, np.ndarray], folds: int = FOLDS, seed: int = SEED) -> dict:
    """scores: настройка -> MRR@10 каждого вопроса. В каждом фолде выбирает лучшую настройку на обучающей части."""
    n = len(next(iter(scores.values())))
    order = np.random.default_rng(seed).permutation(n)
    rows = []
    for fold, held_out in enumerate(np.array_split(order, folds)):
        train = np.setdiff1d(order, held_out)
        best = max(scores, key=lambda key: scores[key][train].mean())
        rows.append({"fold": fold + 1, "params": best, "train_mrr": float(scores[best][train].mean()),
                     "held_out_mrr": float(scores[best][held_out].mean())})
    held_out = [row["held_out_mrr"] for row in rows]
    return {"folds": rows, "mean": float(np.mean(held_out)), "std": float(np.std(held_out))}


def key(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


class Rankings:
    """Ранжирования всех вопросов для всех настроек сетки, top-10 каждое."""

    def __init__(self, retriever: Retriever, questions: list[str]):
        self.retriever, self.questions = retriever, questions
        self.ids = retriever.ids
        self.tokens = [tokenize(retriever.texts[chunk_id]) for chunk_id in self.ids]
        self.query_tokens = [tokenize(q) for q in questions]

    def bm25(self, k1: float, b: float, depth: int = DEPTH) -> list[list[str]]:
        index = BM25Okapi(self.tokens, k1=k1, b=b)
        return [[self.ids[i] for i in np.argsort(-index.get_scores(q))[:depth]] for q in self.query_tokens]

    def dense(self, prompt: str | None, depth: int = DEPTH) -> list[list[str]]:
        vectors = self.chunk_vectors
        queries = self.retriever.embedder.encode(self.questions, prompt_name=prompt, normalize_embeddings=True,
                                                 batch_size=64, show_progress_bar=False)
        similarity = np.asarray(queries, dtype=np.float32) @ vectors.T  # точный косинус вместо HNSW
        return [[self.ids[i] for i in np.argsort(-row)[:depth]] for row in similarity]

    @property
    def chunk_vectors(self) -> np.ndarray:
        if not hasattr(self, "_vectors"):
            rows = dict(self.retriever.connection.execute(
                "SELECT chunk_id, embedding FROM features.chunk_embeddings").fetchall())
            self._vectors = np.stack([np.asarray(getattr(rows[chunk_id], "to_numpy", lambda: rows[chunk_id])(), dtype=np.float32)
                                     for chunk_id in self.ids])
        return self._vectors

    def rerank_scores(self, candidates: list[list[str]]) -> list[dict[str, float]]:
        pairs = [(q, self.retriever.texts[c]) for q, cs in zip(self.questions, candidates) for c in cs]
        flat = self.retriever.reranker.predict(pairs, batch_size=32, show_progress_bar=True)
        scores, start = [], 0
        for cs in candidates:
            scores.append(dict(zip(cs, map(float, flat[start:start + len(cs)]))))
            start += len(cs)
        return scores

    def all(self) -> dict[str, dict[str, list[list[str]]]]:
        result = {"bm25": {key(p): [r[:10] for r in self.bm25(**p)] for p in GRIDS["bm25"]}}
        print("bm25 done")
        dense = {key(p): self.dense(p["prompt"]) for p in GRIDS["dense"]}
        result["dense"] = {k: [r[:10] for r in v] for k, v in dense.items()}
        print("dense done")
        dense_lists, bm25_lists = dense[key(DEFAULTS["dense"])], self.bm25(**DEFAULTS["bm25"])
        result["hybrid"] = {key(p): [fuse(d, b, p["weight"], p["rrf_k"])[:10] for d, b in zip(dense_lists, bm25_lists)]
                            for p in GRIDS["hybrid"]}
        fused = {w: [fuse(d, b, w)[:DEPTH] for d, b in zip(dense_lists, bm25_lists)]
                 for w in sorted({p["weight"] for p in GRIDS["hybrid+rerank"]})}
        union = [list(dict.fromkeys(c for w in fused for c in fused[w][i])) for i in range(len(self.questions))]
        print(f"reranking {sum(map(len, union))} pairs")
        scores = self.rerank_scores(union)
        result["hybrid+rerank"] = {
            key(p): [sorted(f[:p["candidates"]], key=s.get, reverse=True)[:10]
                     for f, s in zip(fused[p["weight"]], scores)] for p in GRIDS["hybrid+rerank"]}
        return result


def metrics(rankings: list[list[str]], gold: list[str]) -> dict[str, float]:
    row = {f"recall@{k}": float(hits(rankings, gold, k).mean()) for k in KS}
    row["mrr@10"] = float(reciprocal_ranks(rankings, gold).mean())
    return row


def tune(rankings: dict, questions: pd.DataFrame) -> dict:
    train = (questions["split"] == "train").to_numpy()
    gold = list(questions["gold_chunk_id"])
    grid, cv, selected, test = [], {}, {}, []
    for method, runs in rankings.items():
        scores = {k: reciprocal_ranks(r, gold) for k, r in runs.items()}
        train_scores = {k: v[train] for k, v in scores.items()}
        grid += [{"method": method, "params": json.loads(k), "train_mrr": float(v.mean())} for k, v in train_scores.items()]
        cv[method] = cross_validate(train_scores)
        for fold in cv[method]["folds"]:
            fold["params"] = json.loads(fold["params"])
        best = max(train_scores, key=lambda k: train_scores[k].mean())
        selected[method] = json.loads(best)
        test_gold = [g for g, t in zip(gold, train) if not t]
        for label, params in (("tuned", best), ("default", key(DEFAULTS[method]))):
            test_rankings = [r for r, t in zip(runs[params], train) if not t]
            test.append({"method": method, "setting": label, "params": json.loads(params),
                         **metrics(test_rankings, test_gold)})
    test_gold = [g for g, t in zip(gold, train) if not t]
    top1 = {m: hits([r for r, t in zip(rankings[m][key(selected[m])], train) if not t], test_gold, 1)
            for m in ("bm25", "hybrid+rerank")}
    p_value = evaluate.mcnemar(pd.Series(top1["bm25"]), pd.Series(top1["hybrid+rerank"]))
    return {"grid": grid, "cv": cv, "selected": selected, "test": test,
            "mcnemar_recall1_bm25_vs_rerank": float(p_value)}


def main():
    retriever = Retriever(device="cuda")
    questions = pd.read_sql("SELECT question_id, split, question, gold_chunk_id FROM cleaned.questions "
                            "ORDER BY split, question_id", retriever.connection)
    rankings = Rankings(retriever, list(questions["question"])).all()
    result = tune(rankings, questions)
    (config.ARTIFACTS / "retrieval_cv.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for method, row in result["cv"].items():
        print(f"{method:14s} CV MRR@10 {row['mean']:.3f} ± {row['std']:.3f}  selected {result['selected'][method]}")
    print(pd.DataFrame(result["test"]).drop(columns="params").round(3).to_string(index=False))
    print("McNemar recall@1 bm25 vs hybrid+rerank (test):", round(result["mcnemar_recall1_bm25_vs_rerank"], 4))


if __name__ == "__main__":
    main()
