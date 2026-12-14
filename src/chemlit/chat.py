"""Шаблон чата модели: одинаковый текст запроса при обучении и при ответе."""
TEMPLATE_OPTIONS = {"enable_thinking": False}  # Qwen3.5 без рассуждений; другие шаблоны параметр игнорируют


def prompt(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **TEMPLATE_OPTIONS)


def completion(tokenizer, messages: list[dict], answer: str) -> str:
    """Ответ вместе с токеном конца реплики, который ставит шаблон этой модели."""
    head = prompt(tokenizer, messages)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": answer}], tokenize=False,
                                         **TEMPLATE_OPTIONS)
    if full.startswith(head) and answer in full[len(head):]:
        return full[len(head):].rstrip("\n")
    return answer + tokenizer.eos_token
