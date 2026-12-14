"""Загрузка модели в 4 битах (QLoRA) так, чтобы она поместилась в 8 ГБ видеопамяти.

bitsandbytes квантует только линейные слои, а эмбеддинги остаются в bf16. У Qwen3.5-9B входные эмбеддинги и
выходной слой раздельные (по 1 млрд параметров), у Gemma 4 E4B есть эмбеддинги по слоям (PLE, 2.8 млрд). Большие
эмбеддинги, не связанные с выходным слоем, держим в оперативной памяти: для них это просто выборка строк таблицы.
Выходной слой остаётся в bf16 на GPU: loss в TRL читает его веса напрямую и не работает с упакованными 4 битами.
"""
import torch
from accelerate import init_empty_weights
from accelerate.hooks import remove_hook_from_module
from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig

BIG_EMBEDDING = 2e8  # параметров


def cpu_embeddings(empty) -> list[str]:
    tied = empty.get_input_embeddings() if empty.config.get_text_config().tie_word_embeddings else None
    return [name for name, module in empty.named_modules()
            if isinstance(module, torch.nn.Embedding) and module is not tied
            and module.weight.numel() > BIG_EMBEDDING]


def device_map(empty, on_cpu: list[str]) -> dict[str, str | int]:
    """Всё на GPU 0, кроме модулей on_cpu."""
    mapping = {}

    def place(prefix: str, module):
        for name, child in module.named_children():
            full = f"{prefix}.{name}" if prefix else name
            if full in on_cpu:
                mapping[full] = "cpu"
            elif any(path.startswith(full + ".") for path in on_cpu):
                place(full, child)
            else:
                mapping[full] = 0
        for name, _ in [*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)]:
            mapping[f"{prefix}.{name}" if prefix else name] = 0

    place("", empty)
    return mapping


def run_on_cpu(embedding: torch.nn.Embedding):
    """Модуль на "cpu" в device_map accelerate не считает на CPU, а копирует его веса на GPU при каждом вызове.
    Забираем веса в оперативную память, снимаем хук и переносим на GPU только результат."""
    hook = embedding._hf_hook
    weight = hook.weights_map["weight"] if getattr(hook, "weights_map", None) is not None else embedding.weight
    remove_hook_from_module(embedding)
    embedding.weight = torch.nn.Parameter(weight.to("cpu", torch.bfloat16), requires_grad=False)
    embedding.register_forward_pre_hook(lambda module, args: tuple(a.to("cpu") for a in args))
    embedding.register_forward_hook(lambda module, args, output: output.to("cuda:0"))


def pin_to_gpu(model: torch.nn.Module) -> torch.nn.Module:
    """generate() перед каждым шагом переносит входы на model.device — устройство первого параметра. Если это
    эмбеддинги на CPU, туда же уедут position_ids, и слои на GPU упадут. Для генерации основное устройство — GPU."""
    cls = type(model)
    model.__class__ = type(cls.__name__, (cls,), {"device": property(lambda self: torch.device("cuda:0"))})
    return model


def load_4bit(model_id: str):
    model_config = AutoConfig.from_pretrained(model_id)
    with init_empty_weights():
        empty = AutoModelForCausalLM.from_config(model_config)
    on_cpu = cpu_embeddings(empty)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True, llm_int8_enable_fp32_cpu_offload=bool(on_cpu))
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, quantization_config=quantization,
        device_map=device_map(empty, on_cpu) if on_cpu else {"": 0})
    for name in on_cpu:
        run_on_cpu(model.get_submodule(name))
    print(f"{type(model).__name__}: {torch.cuda.memory_allocated() / 2**30:.2f} GiB on GPU, "
          f"on CPU: {on_cpu or 'nothing'}")
    return model
