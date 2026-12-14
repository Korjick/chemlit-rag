"""Юнит-тесты без GPU, сети и базы."""
import random

import pandas as pd
import pytest
import torch

from chemlit import chat, documents, evaluate, models, raft


def row(chunk="gold chunk text " * 20, similar=None):
    return pd.Series({"ID": "q1", "Question": "Why?", "Answer": "Because.", "chunk": chunk,
                      "similar_chunks": similar or [f"distractor {i} " * 20 for i in range(5)]})


def test_raft_example_with_gold_cites_its_position():
    rng = random.Random(1)
    examples = [raft.example(row(), rng) for _ in range(50)]
    with_gold = [e for e in examples if e["gold_position"]]
    assert with_gold and len(with_gold) < 50  # примерно 80 % с золотым фрагментом
    for e in with_gold:
        assert len(e["documents"]) == raft.DOCUMENTS
        assert e["documents"][e["gold_position"] - 1] == row()["chunk"]
        assert e["answer"].endswith(f"[{e['gold_position']}]")
    for e in examples:
        if not e["gold_position"]:
            assert e["answer"] == raft.NO_ANSWER and row()["chunk"] not in e["documents"]


def test_messages_number_documents():
    content = raft.messages("Q?", ["first", "second"])[1]["content"]
    assert "[1] first" in content and "[2] second" in content and content.endswith("Question: Q?")


class Template:
    """Токенизатор с шаблоном чата в стиле ChatML."""
    eos_token = "<eos>"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt=False, **kwargs):
        text = "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages)
        return text + ("<|assistant|>" if add_generation_prompt else "")


def test_completion_uses_template_end_of_turn():
    messages = [{"role": "user", "content": "hi"}]
    assert chat.prompt(Template(), messages).endswith("<|assistant|>")
    assert chat.completion(Template(), messages, "answer [1]") == "answer [1]<|end|>"


@pytest.mark.parametrize("prediction, reference, expected", [
    ("The rate increases [2]", "the rate increases", 1.0),
    ("nothing in common", "the rate increases", 0.0),
    ("", "the rate increases", 0.0),
])
def test_token_f1(prediction, reference, expected):
    assert evaluate.token_f1(prediction, reference) == pytest.approx(expected)


def test_score_refusal_and_citation():
    with_gold = {"gold_position": 2, "reference": "a b"}
    without_gold = {"gold_position": None, "reference": "a b"}
    assert evaluate.score(with_gold, {"answer": "a b [2]", "citations": [2], "refused": False})["cited_gold"]
    assert not evaluate.score(with_gold, {"answer": "no", "citations": [], "refused": True})["refusal_correct"]
    assert evaluate.score(without_gold, {"answer": "no", "citations": [], "refused": True})["refusal_correct"]


def test_split_keeps_paragraphs_and_drops_references():
    paragraph = "Sentence about cement hydration. " * 20  # около 660 символов
    markdown = "\n\n".join([paragraph] * 5) + "\n\n## References\n\n1. Some paper."
    chunks = documents.split(markdown, limit=1600)
    assert len(chunks) == 3 and all(len(c) <= 1600 for c in chunks)
    assert not any("Some paper" in c for c in chunks)


def test_clean_unwraps_formulas_and_drops_images():
    text = "LC<sup>3</sup>-50 binds CO<sub>2</sub> ![](img_p2_2.png) see [ref](<http://x.org/a>)"
    assert documents.clean(text) == "LC3-50 binds CO2  see ref"


def test_split_cuts_long_paragraph():
    chunks = documents.split("x" * 4000, limit=1600)
    assert [len(c) for c in chunks] == [1600, 1600, 800]


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(10, 4)
        self.model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
        self.lm_head = torch.nn.Linear(4, 10)


def test_pin_to_gpu_overrides_device_only():
    model = models.pin_to_gpu(Tiny())
    assert model.device == torch.device("cuda:0")  # хотя первый параметр (эмбеддинги) на CPU
    assert type(model).__name__ == "Tiny" and isinstance(model, Tiny)
    assert not hasattr(Tiny(), "device")  # исходный класс не изменён


def test_device_map_puts_only_listed_modules_on_cpu():
    mapping = models.device_map(Tiny(), ["model.embed_tokens"])
    assert mapping == {"model.embed_tokens": "cpu", "model.layers": 0, "lm_head": 0}


def test_fuse_weight_decides_between_rankings():
    from chemlit import tuning
    assert tuning.fuse(["d1", "d2"], ["b1", "b2"], weight=0.9)[0] == "d1"
    assert tuning.fuse(["d1", "d2"], ["b1", "b2"], weight=0.1)[0] == "b1"
    assert tuning.fuse(["x", "d"], ["x", "b"], weight=0.5)[0] == "x"  # общий кандидат складывает вклады


def test_cross_validate_picks_best_setting_on_train_folds():
    import numpy as np
    from chemlit import tuning
    scores = {"good": np.full(50, 0.9), "bad": np.full(50, 0.1)}
    result = tuning.cross_validate(scores, folds=5)
    assert [row["params"] for row in result["folds"]] == ["good"] * 5
    assert result["mean"] == 0.9 and result["std"] == 0.0


def test_tune_selects_and_reports_test_metrics():
    import pandas as pd
    from chemlit import tuning
    questions = pd.DataFrame({"split": ["train"] * 10 + ["test"] * 2, "gold_chunk_id": ["g"] * 12})
    good, bad = [["g", "x"]] * 12, [["x", "g"]] * 12
    rankings = {method: {tuning.key(tuning.DEFAULTS[method]): bad, tuning.key({"alt": 1}): good}
                for method in tuning.DEFAULTS}
    result = tuning.tune(rankings, questions)
    assert result["selected"]["bm25"] == {"alt": 1}
    tuned = [row for row in result["test"] if row["setting"] == "tuned"]
    assert all(row["recall@1"] == 1.0 for row in tuned)
