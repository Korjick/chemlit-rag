"""Оценка ответов на 197 тестовых вопросах ChemLit-QA.

Два режима:
- oracle: документы как при обучении (золотой фрагмент и 3 отвлекающих, в 20 % вопросов золотого нет) — проверяет,
  умеет ли модель найти ответ среди документов, сослаться на верный и отказаться, если ответа нет;
- rag: 4 документа от лучшего метода поиска — работа всей системы целиком.

uv run evaluate --model Qwen/Qwen3.5-9B [--adapter Qwen3.5-9B-r16] [--mode oracle rag] [--limit 20]
"""
import argparse
import json
import random
import re
from collections import Counter

import pandas as pd

from chemlit import config, data, raft

EVAL = config.ARTIFACTS / "eval"


CITATIONS = re.compile(r"\[\d+\]")


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", CITATIONS.sub("", text).lower())


MARKDOWN = re.compile(r"\*\*|^\s*[-*•]\s|^#+\s|^\s*\d+\.\s", re.M)


def format_ok(answer: str) -> bool:
    """Формат ответа системы: дословный отказ или текст без Markdown, который заканчивается ссылкой [n]."""
    answer = answer.strip()
    return answer == raft.NO_ANSWER or (bool(re.search(r"\[\d+\]\.?$", answer)) and not MARKDOWN.search(answer))


def token_f1(prediction: str, reference: str) -> float:
    predicted, expected = tokens(prediction), tokens(reference)
    common = sum((Counter(predicted) & Counter(expected)).values())
    if not predicted or not expected or not common:
        return 0.0
    precision, recall = common / len(predicted), common / len(expected)
    return 2 * precision * recall / (precision + recall)


def oracle_cases(seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    cases = []
    for _, row in data.load("test").iterrows():
        item = raft.example(row, rng)
        cases.append({"id": row["ID"], "question": row["Question"], "reference": row["Answer"],
                      "difficulty": row["Difficulty"], "reasoning_type": row["Reasoning_type"],
                      "documents": item["documents"], "gold_position": item["gold_position"]})
    return cases


def rag_cases(method: str = "hybrid+rerank", k: int = 4) -> list[dict]:
    """Документы от поиска. Считаются один раз — на GPU, пока LLM ещё не загружена, — и сохраняются в файл,
    поэтому все модели отвечают по одним и тем же документам."""
    path = EVAL / f"cases__rag__{method}__k{k}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    import torch
    from chemlit.retrieval import Retriever
    retriever = Retriever(device="cuda" if torch.cuda.is_available() else None)
    questions = pd.read_sql("SELECT q.question_id, q.question, q.answer, q.difficulty, q.reasoning_type, "
                            "q.gold_chunk_id FROM cleaned.questions q WHERE split = 'test' ORDER BY question_id",
                            retriever.connection)
    cases = []
    for row in questions.itertuples():
        found = retriever.search(row.question, k=k, method=method)
        cases.append({"id": row.question_id, "question": row.question, "reference": row.answer,
                      "difficulty": row.difficulty, "reasoning_type": row.reasoning_type,
                      "documents": [retriever.texts[chunk_id] for chunk_id in found],
                      "gold_position": found.index(row.gold_chunk_id) + 1 if row.gold_chunk_id in found else None})
    retriever.connection.close()
    EVAL.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    return cases


def score(case: dict, result: dict) -> dict:
    refused = result["refused"]
    has_gold = case["gold_position"] is not None
    return {
        "token_f1": token_f1(result["answer"], case["reference"]) if has_gold else None,
        "refused": refused,
        "refusal_correct": refused == (not has_gold),
        "cited_gold": has_gold and case["gold_position"] in result["citations"],
    }


def run(model_id: str, adapter: str | None, modes: list[str], limit: int | None,
        only: tuple[str, ...] = ("base", "lora")):
    """С адаптером прогоняет оба варианта (base и lora) за одну загрузку модели."""
    import gc
    import torch
    from chemlit.generate import Generator
    EVAL.mkdir(parents=True, exist_ok=True)
    cases_by_mode = {mode: (oracle_cases() if mode == "oracle" else rag_cases())[:limit] for mode in modes}
    gc.collect()
    torch.cuda.empty_cache()  # модели поиска выгружены, вся видеопамять — для LLM
    generator = Generator(model_id, adapter)
    short = model_id.split("/")[-1]
    variants = [(False, short)] * ("base" in only) + [(True, f"{short}__{adapter}")] * bool(adapter and "lora" in only)
    for mode, cases in cases_by_mode.items():
        for use_adapter, name in variants:
            path = EVAL / f"{mode}__{name}.jsonl"
            path.with_suffix(".judge.jsonl").unlink(missing_ok=True)  # вердикты старых ответов больше не верны
            with path.open("w", encoding="utf-8") as file:
                for n, case in enumerate(cases, 1):
                    result = generator.answer(case["question"], case["documents"], use_adapter=use_adapter)
                    record = {**{k: v for k, v in case.items() if k != "documents"}, **result,
                              **score(case, result), "model": model_id,
                              "adapter": adapter if use_adapter else None, "mode": mode}
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if n % 20 == 0:
                        print(f"{mode} {name}: {n}/{len(cases)}", flush=True)
            print(name, mode, summary(pd.read_json(path, lines=True)).to_string(), sep="\n")


def summary(frame: pd.DataFrame) -> pd.DataFrame:
    with_gold = frame[frame["gold_position"].notna()]
    without_gold = frame[frame["gold_position"].isna()]
    row = {
        "n": len(frame),
        "token_f1": with_gold["token_f1"].mean(),
        "cited_gold": with_gold["cited_gold"].mean(),
        "refusal_correct": without_gold["refused"].mean() if len(without_gold) else None,
        "false_refusals": with_gold["refused"].mean(),
        "format_ok": frame["answer"].map(format_ok).mean(),
        "words": frame["answer"].str.split().str.len().mean(),
        "seconds": frame["seconds"].mean(),
    }
    if "judge_score" in frame:
        row["judge_score"] = with_gold["judge_score"].mean()
        row["judge_correct"] = (with_gold["verdict"] == "correct").mean()
    return pd.DataFrame([row]).round(3)


def load_runs() -> pd.DataFrame:
    """Все прогоны из artifacts/eval вместе с вердиктами судьи, если они есть."""
    frames = []
    for path in sorted(EVAL.glob("*.jsonl")):
        if path.name.endswith(".judge.jsonl"):
            continue
        frame = pd.read_json(path, lines=True)
        # отказ пересчитывается по тексту ответа: так все прогоны оцениваются текущим шаблоном raft.REFUSAL
        frame["refused"] = frame["answer"].map(lambda answer: bool(raft.REFUSAL.search(answer)))
        frame["refusal_correct"] = frame["refused"] == frame["gold_position"].isna()
        frame["format_ok"] = frame["answer"].map(format_ok)
        verdicts = path.with_suffix(".judge.jsonl")
        if verdicts.exists():
            frame = frame.merge(pd.read_json(verdicts, lines=True)[["id", "verdict", "judge_score"]], on="id",
                                how="left")
        frame["run"] = path.stem
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def mcnemar(a: pd.Series, b: pd.Series) -> float:
    """Точный тест Макнемара для парных бинарных исходов: биномиальный тест на несовпадающих парах."""
    from scipy.stats import binomtest
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    return binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0


# Бинарные исходы для парного сравнения: (название, вопросы, исход)
OUTCOMES = [
    ("refusal_correct", lambda f: f["gold_position"].isna(), lambda f: f["refused"]),
    ("cited_gold", lambda f: f["gold_position"].notna(), lambda f: f["cited_gold"]),
    ("judge_correct", lambda f: f["gold_position"].notna(), lambda f: f["verdict"] == "correct"),
    ("format_ok", lambda f: f["answer"].notna(), lambda f: f["answer"].map(format_ok)),
]


def significance(runs: pd.DataFrame) -> pd.DataFrame:
    """Все пары прогонов внутри режима: доли успеха на одних и тех же вопросах и p-value Макнемара."""
    rows = []
    for mode, group in runs.groupby("mode"):
        names = sorted(group["run"].unique())
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                a = group[group["run"] == first].set_index("id")
                b = group[group["run"] == second].set_index("id").loc[a.index]
                for metric, subset, outcome in OUTCOMES:
                    if metric == "judge_correct" and ("verdict" not in a or "verdict" not in b):
                        continue
                    mask = subset(a).to_numpy()
                    x, y = outcome(a[mask]).astype(bool), outcome(b[mask]).astype(bool)
                    rows.append({"mode": mode, "a": first, "b": second, "metric": metric, "n": int(mask.sum()),
                                 "a_rate": x.mean(), "b_rate": y.mean(), "p_value": mcnemar(x, y)})
    return pd.DataFrame(rows).round(4)


def report():
    runs = load_runs()
    table = pd.concat([summary(group).assign(mode=mode, model=model, adapter=adapter if isinstance(adapter, str) else "—")
                       for (mode, model, adapter), group in runs.groupby(["mode", "model", "adapter"], dropna=False)])
    columns = ["mode", "model", "adapter", *[c for c in table.columns if c not in ("mode", "model", "adapter")]]
    table = table[columns].sort_values(["mode", "model", "adapter"])
    table.to_csv(EVAL / "summary.csv", index=False)
    print(table.to_string(index=False))
    tests = significance(runs)
    tests.to_csv(EVAL / "mcnemar.csv", index=False)
    print("\nMcNemar (paired, same questions):")
    print(tests.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true", help="только сводная таблица по готовым прогонам")
    parser.add_argument("--model")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--mode", nargs="+", default=["oracle", "rag"], choices=["oracle", "rag"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--variants", nargs="+", default=["base", "lora"], choices=["base", "lora"])
    args = parser.parse_args()
    if args.report:
        return report()
    if not args.model:
        parser.error("--model is required")
    run(args.model, args.adapter, args.mode, args.limit, tuple(args.variants))


if __name__ == "__main__":
    main()
