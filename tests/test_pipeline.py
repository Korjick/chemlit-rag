"""Тесты поиска, оценки, судьи, генерации и обучения на фейках: без GPU, сети и базы."""
import json
import re

import httpx
import numpy as np
import pandas as pd
import pytest
import torch

from chemlit import data, evaluate, generate, judge, retrieval, train

CHUNKS = {
    "a": "Cement hydration produces calcium silicate hydrate gel.",
    "b": "Lithium cobalt oxide is a common cathode material.",
    "c": "Zeolites are microporous aluminosilicate catalysts.",
}


class Rows:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows


class Connection:
    """Отвечает на запрос фрагментов и на векторный поиск заранее заданным порядком."""

    def __init__(self, dense_order=("c", "b", "a")):
        self.dense_order = list(dense_order)
        self.queries = []

    def execute(self, query, params=None):
        self.queries.append(query)
        if "features.chunk_embeddings" in query:
            return Rows([(chunk_id,) for chunk_id in self.dense_order[:params[2]]])
        return Rows([(chunk_id, text, "ChemLit-QA") for chunk_id, text in sorted(CHUNKS.items())])


class Embedder:
    def encode(self, text, **kwargs):
        return np.zeros(4)


class Reranker:
    """Выше всех ставит фрагмент со словом из вопроса."""

    def predict(self, pairs):
        return np.array([float(any(w in text.lower() for w in re.findall(r"\w+", q.lower()) if len(w) > 4))
                         for q, text in pairs])


@pytest.fixture
def retriever():
    instance = retrieval.Retriever(Connection())
    instance.__dict__["embedder"] = Embedder()
    instance.__dict__["reranker"] = Reranker()
    return instance


def test_bm25_finds_chunk_by_words(retriever):
    assert retriever.search("What does cement hydration produce?", k=1, method="bm25") == ["a"]


def test_dense_uses_vector_order(retriever):
    assert retriever.search("anything", k=2, method="dense") == ["c", "b"]


def test_hybrid_fuses_both_rankings(retriever):
    ranking = retriever.search("cathode material lithium", k=3, method="hybrid", weight=0.5)
    assert sorted(ranking) == ["a", "b", "c"] and ranking[0] == "b"  # b второй в dense и первый в BM25
    assert retriever.hybrid("cathode material lithium", 1, weight=1.0) == ["c"]  # только векторный


def test_rerank_and_unknown_method(retriever):
    assert retriever.search("zeolites catalysts", k=1, method="hybrid+rerank")[0] == "c"
    with pytest.raises(ValueError):
        retriever.search("q", method="magic")


def test_reload_drops_bm25_index(retriever):
    retriever.bm25("cement", 1)
    assert "bm25_index" in retriever.__dict__
    retriever.reload()
    assert "bm25_index" not in retriever.__dict__ and retriever.sources["a"] == "ChemLit-QA"


def test_metrics():
    result = retrieval.metrics([["a", "b"], ["c", "a"], ["b", "c"]], ["a", "a", "a"])
    assert result["recall@1"] == pytest.approx(1 / 3)
    assert result["recall@3"] == pytest.approx(2 / 3)
    assert result["mrr@10"] == pytest.approx((1 + 0.5 + 0) / 3)


def eval_records(run_name, adapter, f1, refused_without_gold):
    rows = [
        {"id": "q1", "gold_position": 1, "token_f1": f1, "cited_gold": True, "refused": False, "seconds": 1.0},
        {"id": "q2", "gold_position": 2, "token_f1": 0.0, "cited_gold": False, "refused": True, "seconds": 2.0},
        {"id": "q3", "gold_position": None, "token_f1": None, "cited_gold": False,
         "refused": refused_without_gold, "seconds": 1.0},
    ]
    return [{**row, "answer": "The answer is not in the documents." if row["refused"] else "Some answer [1].",
             "model": "Qwen/Qwen3.5-9B", "adapter": adapter, "mode": "oracle"} for row in rows]


def test_summary_counts_gold_and_refusals():
    frame = pd.DataFrame(eval_records("x", None, 0.8, True))
    row = evaluate.summary(frame).iloc[0]
    assert row["n"] == 3
    assert row["token_f1"] == pytest.approx(0.4)
    assert row["cited_gold"] == pytest.approx(0.5)
    assert row["false_refusals"] == pytest.approx(0.5)
    assert row["refusal_correct"] == pytest.approx(1.0)


def test_report_merges_judge_verdicts(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "EVAL", tmp_path)
    for name, adapter, f1 in (("oracle__base", None, 0.6), ("oracle__lora", "r16", 0.9)):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in eval_records(name, adapter, f1, adapter is not None)))
        verdicts = [{"id": "q1", "verdict": "correct", "judge_score": 1.0},
                    {"id": "q2", "verdict": "incorrect", "judge_score": 0.0},
                    {"id": "q3", "verdict": None, "judge_score": None}]
        path.with_suffix(".judge.jsonl").write_text("\n".join(json.dumps(v) for v in verdicts))
    runs = evaluate.load_runs()
    assert len(runs) == 6 and set(runs["run"]) == {"oracle__base", "oracle__lora"}
    evaluate.report()
    table = pd.read_csv(tmp_path / "summary.csv")
    assert sorted(table["adapter"]) == ["r16", "—"]
    assert set(table["judge_score"]) == {0.5}
    assert table.set_index("adapter").loc["r16", "refusal_correct"] == 1.0


@pytest.mark.parametrize("answer, ok", [
    ("The answer is not in the documents.", True),
    ("Ettringite forms at early ages [2].", True),
    ("Ettringite forms at early ages [2]", True),
    ("**Ettringite** forms at early ages [2].", False),
    ("Based on the documents:\n- ettringite [1]\n- AFm [2]", False),
    ("Ettringite forms at early ages.", False),
])
def test_format_ok(answer, ok):
    assert evaluate.format_ok(answer) == ok


def test_mcnemar_uses_only_discordant_pairs():
    same = pd.Series([True, False] * 10)
    assert evaluate.mcnemar(same, same) == 1.0
    better = pd.Series([True] * 20)
    assert evaluate.mcnemar(pd.Series([False] * 12 + [True] * 8), better) < 0.001  # 12 : 0


def test_significance_pairs_runs_on_same_questions(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "EVAL", tmp_path)
    for name, adapter in (("oracle__base", None), ("oracle__lora", "r16")):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in eval_records(name, adapter, 0.5, adapter is not None)))
    tests = evaluate.significance(evaluate.load_runs())
    assert set(tests["metric"]) == {"refusal_correct", "cited_gold", "format_ok"}  # без вердиктов судьи
    refusal = tests[tests["metric"] == "refusal_correct"].iloc[0]
    assert (refusal["n"], refusal["a_rate"], refusal["b_rate"]) == (1, 0.0, 1.0)


def test_oracle_cases_follow_raft(monkeypatch):
    frame = pd.DataFrame([{"ID": f"q{i}", "Question": "Why?", "Answer": "Because.", "Difficulty": "Easy",
                           "Reasoning_type": "Explanatory", "chunk": f"gold {i} " * 30,
                           "similar_chunks": [f"other {j} " * 30 for j in range(5)]} for i in range(20)])
    monkeypatch.setattr(data, "load", lambda split: frame)
    cases = evaluate.oracle_cases()
    assert len(cases) == 20 and all(len(c["documents"]) == 4 for c in cases)
    assert evaluate.oracle_cases() == cases  # тот же seed — те же документы для всех моделей


def test_data_load_parses_similar_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(data.config, "RAW", tmp_path)
    pd.DataFrame({"chunk": ["x"], "similar_chunks": ["['a', 'b']"]}).to_csv(tmp_path / "test.csv", index=False)
    assert data.load("test")["similar_chunks"][0] == ["a", "b"]


def record(**overrides):
    return {"id": "q1", "question": "Q?", "reference": "R.", "answer": "A [1]", "gold_position": 1,
            "refused": False, **overrides}


def deepseek(content, calls=None):
    def handler(request):
        if calls is not None:
            calls.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_judge_skips_api_without_gold_and_for_refusals():
    client = deepseek("{}")  # судья не должен его вызывать
    assert judge.judged(record(gold_position=None), client)["verdict"] is None
    refused = judge.judged(record(refused=True), client)
    assert refused["verdict"] == "incorrect" and refused["judge_score"] == 0.0


def test_judge_asks_model_and_scores():
    calls = []
    result = judge.judged(record(), deepseek('{"verdict": "partial", "contradictions": [], "reason": "r"}', calls))
    assert result["judge_score"] == 0.5 and result["judge_model"] == judge.MODEL
    assert calls[0]["model"] == judge.MODEL and calls[0]["temperature"] == 0


def test_judge_rejects_invalid_verdict():
    with pytest.raises(ValueError):
        judge.ask(deepseek('{"verdict": "great"}'), record())


def test_judge_file_is_resumable(tmp_path):
    path = tmp_path / "oracle__x.jsonl"
    path.write_text("\n".join(json.dumps(record(id=f"q{i}")) for i in range(3)))
    calls = []
    client = deepseek('{"verdict": "correct", "contradictions": [], "reason": "r"}', calls)
    judge.judge_file(path, client, workers=2)
    judge.judge_file(path, client, workers=2)  # второй запуск ничего не отправляет
    assert len(calls) == 3
    assert len(path.with_suffix(".judge.jsonl").read_text().splitlines()) == 3


class Encoding(dict):
    def __getattr__(self, name):
        return self[name]

    def to(self, device):
        return self


class Tokenizer:
    pad_token_id, eos_token_id = None, 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt=False, **kwargs):
        return "".join(m["content"] for m in messages)

    def __call__(self, text, **kwargs):
        return Encoding(input_ids=torch.tensor([[1, 2, 3]]))

    def decode(self, ids, skip_special_tokens):
        return " The answer is not in the documents. " if ids.tolist() == [9] else "Ettringite forms [2]."


class Model:
    def __init__(self):
        self.adapter_disabled = False

    def generate(self, input_ids, **kwargs):
        return torch.tensor([[1, 2, 3, 9 if self.adapter_disabled else 7]])

    def disable_adapter(self):
        model = self

        class Off:
            def __enter__(self):
                model.adapter_disabled = True

            def __exit__(self, *args):
                model.adapter_disabled = False
        return Off()


@pytest.fixture
def generator():
    instance = generate.Generator.__new__(generate.Generator)
    instance.model_id, instance.adapter = "Qwen/Qwen3.5-9B", "Qwen3.5-9B-r16"
    instance.tokenizer, instance.model = Tokenizer(), Model()
    instance.stop_ids = [0]
    instance.lock = __import__("threading").Lock()
    return instance


def test_generator_lora_and_base_variants(generator):
    lora = generator.answer("Q?", ["doc"], use_adapter=True)
    assert lora["variant"] == "lora" and lora["citations"] == [2] and not lora["refused"]
    assert lora["prompt_tokens"] == 3
    base = generator.answer("Q?", ["doc"], use_adapter=False)
    assert base["variant"] == "base" and base["refused"] and base["answer"].startswith("The answer")
    assert not generator.model.adapter_disabled
    assert generator.name == "Qwen3.5-9B + Qwen3.5-9B-r16"


@pytest.mark.parametrize("configured, expected", [(248044, [248046, 248044]), ([1, 248046], [248046, 1]),
                                                  (None, [248046])])
def test_stop_ids_include_end_of_turn(configured, expected):
    tokenizer = type("T", (), {"eos_token_id": 248046})()
    config = type("C", (), {"eos_token_id": configured})()
    assert generate.stop_ids(tokenizer, config) == expected


@pytest.mark.parametrize("text, refused", [
    ("The answer is not in the documents.", True),
    ("This information is not present in the provided documents.", True),
    ("The provided documents do not contain information about how COS acts.", True),
    ("The documents show the rate increases [1].", False),
])
def test_refusal_pattern(text, refused):
    assert bool(generate.REFUSAL.search(text)) == refused


@pytest.mark.parametrize("name, targeted", [
    ("model.language_model.layers.0.self_attn.q_proj", True),
    ("model.language_model.layers.3.linear_attn.in_proj_qkv", True),
    ("model.language_model.layers.0.mlp.down_proj", True),
    ("model.visual.blocks.0.attn.q_proj", False),
    ("model.audio_tower.layers.0.self_attn.k_proj", False),
    ("model.language_model.embed_tokens", False),
])
def test_lora_targets_only_language_layers(name, targeted):
    assert bool(re.fullmatch(train.TARGET_MODULES, name)) == targeted


def test_prompt_completion_dataset(tmp_path):
    path = tmp_path / "sft.jsonl"
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    path.write_text(json.dumps({"messages": messages, "answer": "A [1]"}))
    dataset = train.prompt_completion(Tokenizer(), path)
    assert dataset[0]["prompt"] == "SU" and dataset[0]["completion"].startswith("A [1]")
