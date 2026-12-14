"""LLM-судья для офлайн-оценки ответов (в работающем сервисе не используется).

Сравнивает ответ модели с эталонным ответом ChemLit-QA: correct / partial / incorrect и противоречия эталону.
Балл: correct = 1, partial = 0.5, incorrect = 0. Вопросы без золотого документа судья не оценивает: для них
есть метрика верного отказа. Отказ при наличии ответа — сразу incorrect.

uv run judge                    оценить все файлы artifacts/eval/*.jsonl (уже оценённые ответы пропускаются)
Настройки в .env: JUDGE_API (OpenAI-совместимый адрес), JUDGE_MODEL, JUDGE_API_KEY.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import httpx

from chemlit import config

# Любой OpenAI-совместимый API: адрес, модель и ключ берутся из .env (JUDGE_API, JUDGE_MODEL, JUDGE_API_KEY)
API = os.environ.get("JUDGE_API", "https://api.deepseek.com").rstrip("/")
URL = API if API.endswith("/chat/completions") else f"{API}/chat/completions"
MODEL = os.environ.get("JUDGE_MODEL", "deepseek-flash")
SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

PROMPT = """You grade an answer to a chemistry question against the reference answer.
Verdicts:
- correct: the answer states all the key facts of the reference, possibly in other words;
- partial: the answer states only some of the key facts, or states them vaguely (for example without the number);
- incorrect: the answer misses the key facts or contradicts the reference.
Also list the claims of the answer that contradict the reference. Additional claims that do not contradict it are fine.
Judge only the content, not the style, length or citations like [1].
Reply in JSON: {"verdict": "correct" | "partial" | "incorrect", "contradictions": ["..."], "reason": "one sentence"}"""


def ask(client: httpx.Client, record: dict) -> dict:
    user = (f"Question: {record['question']}\n\nReference answer: {record['reference']}\n\n"
            f"Answer to grade: {record['answer']}")
    for attempt in range(4):
        try:
            response = client.post(URL, json={
                "model": MODEL, "temperature": 0, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": user}]})
            response.raise_for_status()
            verdict = json.loads(response.json()["choices"][0]["message"]["content"])
            if verdict.get("verdict") in SCORES:
                return verdict
        except (httpx.HTTPError, json.JSONDecodeError, KeyError):
            if attempt == 3:
                raise
    raise ValueError(f"no valid verdict for {record['id']}")


def judged(record: dict, client: httpx.Client) -> dict:
    if record["gold_position"] is None:
        verdict = {"verdict": None, "contradictions": [], "reason": "no gold document: graded by refusal"}
    elif record["refused"]:
        verdict = {"verdict": "incorrect", "contradictions": [], "reason": "refused although the answer was given"}
    else:
        verdict = ask(client, record)
    return {"id": record["id"], **verdict, "judge_score": SCORES.get(verdict["verdict"]), "judge_model": MODEL}


def judge_file(path, client: httpx.Client, workers: int = 8):
    out = path.with_suffix(".judge.jsonl")
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    pending = [record for line in path.read_text(encoding="utf-8").splitlines()
               if (record := json.loads(line))["id"] not in done]
    if not pending:
        return
    with ThreadPoolExecutor(workers) as pool, out.open("a", encoding="utf-8") as file:
        for result in pool.map(lambda record: judged(record, client), pending):
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"{path.name}: judged {len(pending)}")


def main():
    key = os.environ.get("JUDGE_API_KEY")
    if not key:
        raise SystemExit("JUDGE_API_KEY is not set (.env)")
    with httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=120) as client:
        for path in sorted((config.ARTIFACTS / "eval").glob("*.jsonl")):
            if not path.name.endswith(".judge.jsonl"):
                judge_file(path, client)


if __name__ == "__main__":
    main()
