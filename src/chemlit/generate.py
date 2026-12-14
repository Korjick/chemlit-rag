"""Ответ модели по найденным документам: базовая модель или базовая модель с LoRA-адаптером.

Адаптер накладывается на уже загруженную модель, а для ответа без него PEFT временно отключает адаптер.
Так один процесс отвечает обоими вариантами для A/B-теста, и модель в памяти одна.
"""
import contextlib
import re
import threading
import time

from chemlit import chat, config  # первым: задаёт переменные окружения до импорта transformers

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from chemlit import models, raft

CITATION = re.compile(r"\[(\d+)\]")
REFUSAL = raft.REFUSAL


def stop_ids(tokenizer, generation_config) -> list[int]:
    """Конец реплики по шаблону чата (eos токенизатора, у Qwen3.5 — <|im_end|>) и eos из конфига модели
    (у Qwen3.5 только <|endoftext|>). Без первого модель после ответа может дописывать новую реплику."""
    configured = generation_config.eos_token_id
    configured = configured if isinstance(configured, list) else [configured] if configured is not None else []
    return list(dict.fromkeys([tokenizer.eos_token_id, *configured]))


class Generator:
    def __init__(self, model_id: str, adapter: str | None = None):
        self.model_id, self.adapter = model_id, adapter
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = models.pin_to_gpu(models.load_4bit(model_id))
        if adapter:
            # Если в карте устройств есть "cpu", PEFT снимает хуки accelerate и раскладывает модель заново —
            # она целиком уезжает на CPU. Эмбеддинги на CPU мы уже обслуживаем сами (models.run_on_cpu).
            self.model.__dict__.pop("hf_device_map", None)
            self.model = PeftModel.from_pretrained(self.model, str(config.ARTIFACTS / "adapters" / adapter))
        self.model.eval()
        self.stop_ids = stop_ids(self.tokenizer, self.model.generation_config)
        self.lock = threading.Lock()  # одна видеокарта: запросы генерируются по очереди

    @property
    def name(self) -> str:
        return f"{self.model_id.split('/')[-1]}{' + ' + self.adapter if self.adapter else ''}"

    @torch.inference_mode()
    def answer(self, question: str, documents: list[str], use_adapter: bool = True,
               max_new_tokens: int = 160) -> dict:
        prompt = chat.prompt(self.tokenizer, raft.messages(question, documents))
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        adapter_off = self.model.disable_adapter() if self.adapter and not use_adapter else contextlib.nullcontext()
        with self.lock, adapter_off:
            started = time.monotonic()
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                         eos_token_id=self.stop_ids, pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
            seconds = time.monotonic() - started
        text = self.tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        return {"answer": text, "citations": [int(n) for n in CITATION.findall(text)],
                "refused": bool(REFUSAL.search(text)), "seconds": seconds,
                "prompt_tokens": int(inputs.input_ids.shape[1]),
                "variant": "lora" if self.adapter and use_adapter else "base"}
