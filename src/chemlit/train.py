"""QLoRA-дообучение Qwen3.5 на примерах RAFT.

Пример пробного запуска: uv run train --model Qwen/Qwen3.5-4B --max-steps 20
"""
import argparse
import json
import time

from chemlit import chat, config  # первым: задаёт переменные окружения до импорта transformers

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

from chemlit import models

# Линейные слои языковой части. Qwen3.5: внимание, Gated DeltaNet и MLP (как в ChemRAG); Gemma 4: внимание и MLP.
# Визуальную и аудио-часть мультимодальных моделей не трогаем.
SUFFIXES = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
            "gate_proj", "up_proj", "down_proj"]
TARGET_MODULES = rf"^(?!.*(vision|visual|audio)).*\.({'|'.join(SUFFIXES)})$"


def prompt_completion(tokenizer, path) -> Dataset:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return Dataset.from_list([{
        "prompt": chat.prompt(tokenizer, row["messages"]),
        "completion": chat.completion(tokenizer, row["messages"], row["answer"]),
    } for row in rows])


class Speed(TrainerCallback):
    started = None

    def on_train_begin(self, args, state, control, **kwargs):
        torch.cuda.reset_peak_memory_stats()

    def on_step_begin(self, args, state, control, **kwargs):
        if state.global_step == 1:
            self.started = time.monotonic()

    def on_train_end(self, args, state, control, **kwargs):
        steps = state.global_step - 1
        if self.started and steps > 0:
            print(f"\n{(time.monotonic() - self.started) / steps:.1f} s per optimizer step")
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-length", type=int, default=2688)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    name = args.name or f"{args.model.split('/')[-1]}-r{args.rank}"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = models.load_4bit(args.model)

    train = prompt_completion(tokenizer, config.PROCESSED / "sft_train.jsonl")
    evaluation = prompt_completion(tokenizer, config.PROCESSED / "sft_eval.jsonl")
    print("completion example:", repr(train[0]["completion"][-60:]), "| prompt end:", repr(train[0]["prompt"][-40:]))
    lengths = [len(tokenizer(p + c).input_ids) for p, c in zip(train["prompt"], train["completion"])]
    print(f"tokens per example: mean {sum(lengths) / len(lengths):.0f}, max {max(lengths)}, "
          f"over {args.max_length}: {sum(n > args.max_length for n in lengths)}")

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train,
        eval_dataset=evaluation,
        peft_config=LoraConfig(task_type="CAUSAL_LM", r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                               target_modules=TARGET_MODULES),
        args=SFTConfig(
            output_dir=str(config.ARTIFACTS / "checkpoints" / name),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=5,
            max_length=args.max_length,
            completion_only_loss=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=True,
            logging_steps=1 if args.max_steps > 0 else 5,
            eval_strategy="no" if args.max_steps > 0 else "epoch",
            save_strategy="no" if args.max_steps > 0 else "epoch",
            report_to="none",
            seed=42,
        ),
        callbacks=[Speed()],
    )
    trainer.model.print_trainable_parameters()
    trainer.train()
    if args.max_steps < 0:
        path = config.ARTIFACTS / "adapters" / name
        trainer.save_model(str(path))
        print(f"adapter -> {path}")


if __name__ == "__main__":
    main()
