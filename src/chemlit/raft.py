"""Примеры для дообучения в формате RAFT (Zhang et al., 2024, arXiv 2403.10131).

В каждом примере вопрос и несколько пронумерованных документов: золотой фрагмент и отвлекающие
фрагменты из similar_chunks. С вероятностью 1 - P_GOLD золотого фрагмента нет, и модель учится
отвечать, что ответа в документах нет. Ответ заканчивается ссылкой на документ [n].
"""
import json
import random
import re

import pandas as pd

from chemlit import config, data

P_GOLD = 0.8
DOCUMENTS = 4
NO_ANSWER = "The answer is not in the documents."
# Отказ: дословная фраза из обучения и свободные формулировки, которыми отказываются базовые модели
# («The provided documents do not contain information about…»)
REFUSAL = re.compile(
    r"not (in|contained in|present in|found in|available in) the (provided )?documents"
    r"|documents? (do|does) not (contain|provide|mention|include|specify|state|explain)"
    r"|no (information|mention) (about|on|of|regarding)|cannot be determined from the (provided )?documents", re.I)
EVAL_SHARE = 0.1


def render_documents(documents: list[str]) -> str:
    return "\n\n".join(f"[{n}] {text.strip()}" for n, text in enumerate(documents, 1))


def messages(question: str, documents: list[str]) -> list[dict]:
    return [
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": f"Documents:\n{render_documents(documents)}\n\nQuestion: {question}"},
    ]


def example(row: pd.Series, rng: random.Random) -> dict:
    distractors = rng.sample(row["similar_chunks"], min(DOCUMENTS, len(row["similar_chunks"])))
    if rng.random() < P_GOLD:
        documents = distractors[:DOCUMENTS - 1] + [row["chunk"]]
        rng.shuffle(documents)
        gold = documents.index(row["chunk"]) + 1
        answer = f"{row['Answer'].strip()} [{gold}]"
    else:
        documents, gold, answer = distractors, None, NO_ANSWER
    return {"id": row["ID"], "messages": messages(row["Question"], documents), "answer": answer,
            "documents": documents, "gold_position": gold}


def build(frame: pd.DataFrame, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    return [example(row, rng) for _, row in frame.iterrows()]


def main():
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    examples = build(data.load("train"))
    random.Random(0).shuffle(examples)
    cut = int(len(examples) * EVAL_SHARE)
    for name, part in (("sft_eval", examples[:cut]), ("sft_train", examples[cut:])):
        path = config.PROCESSED / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in part), encoding="utf-8")
        refusals = sum(item["answer"] == NO_ANSWER for item in part)
        print(f"{name}: {len(part)} examples, {refusals} without the gold chunk -> {path}")


if __name__ == "__main__":
    main()
