#!/usr/bin/env python3
"""SFT training for medical triage — multi-turn, per-turn loss averaging.

Every assistant turn (ASK or SUBMIT) gets equal weight regardless of length.
Short ASK (5 tokens) and long SUBMIT (200 tokens) contribute equally to loss.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Data loading + tokenization
# ---------------------------------------------------------------------------

def load_chat_data(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def find_assistant_spans(
    input_ids: list[int],
    tokenizer,
) -> list[tuple[int, int]]:
    """Find (start, end) spans of every assistant turn.

    Uses <|im_start|>assistant and <|im_end|> markers to locate spans.
    Spans INCLUDE the content tokens between markers, EXCLUDE markers themselves.
    """
    im_start = tokenizer.encode("<|im_start|>", add_special_tokens=False)
    im_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    assistant = tokenizer.encode("assistant", add_special_tokens=False)

    spans = []
    i = 0
    while i < len(input_ids):
        # Look for <|im_start|>assistant
        marker_len = len(im_start) + len(assistant)
        if i + marker_len > len(input_ids):
            break
        if (list(input_ids[i:i+len(im_start)]) == im_start and
            list(input_ids[i+len(im_start):i+marker_len]) == assistant):
            # Find the newline after "assistant" — content starts after it
            content_start = i + marker_len
            # Skip trailing newline if present
            if content_start < len(input_ids) and input_ids[content_start] == tokenizer.encode("\n", add_special_tokens=False)[0]:
                content_start += 1

            # Find next <|im_end|>
            content_end = content_start
            while content_end < len(input_ids):
                if content_end + len(im_end) <= len(input_ids):
                    if list(input_ids[content_end:content_end+len(im_end)]) == im_end:
                        break
                content_end += 1

            if content_end > content_start:
                spans.append((content_start, content_end))
            i = content_end + len(im_end)
        else:
            i += 1

    return spans


def collate_fn(batch: list[dict], tokenizer, max_length: int = 1024):
    """Tokenize batch, return input_ids + labels + turn_spans."""
    pad_id = tokenizer.pad_token_id or 0

    all_ids, all_labels, all_spans, all_weights = [], [], [], []

    for item in batch:
        messages = item["messages"]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False,
        )
        encoded = tokenizer(text, truncation=True, max_length=max_length)
        ids = encoded["input_ids"]

        # Find assistant spans
        spans = find_assistant_spans(ids, tokenizer)

        # Build labels: -100 everywhere except inside assistant spans
        labels = [-100] * len(ids)
        for start, end in spans:
            for j in range(start, end):
                labels[j] = ids[j]

        all_ids.append(ids)
        all_labels.append(labels)
        all_spans.append(spans)
        all_weights.append(float(item.get("sample_weight", 1.0)))

    # Pad
    max_len = max(len(ids) for ids in all_ids)
    padded_ids, padded_labels, padded_mask = [], [], []

    for ids, labs in zip(all_ids, all_labels):
        pad_n = max_len - len(ids)
        padded_ids.append(ids + [pad_id] * pad_n)
        padded_labels.append(labs + [-100] * pad_n)
        padded_mask.append([1] * len(ids) + [0] * pad_n)

    return {
        "input_ids": torch.tensor(padded_ids),
        "labels": torch.tensor(padded_labels),
        "attention_mask": torch.tensor(padded_mask),
        "turn_spans": all_spans,
        "sample_weights": torch.tensor(all_weights, dtype=torch.float32),
    }


# ---------------------------------------------------------------------------
# Custom Trainer with per-turn loss averaging
# ---------------------------------------------------------------------------

class PerTurnTrainer(Trainer):
    """Trainer where each assistant turn contributes equally to loss.

    loss = mean over turns of (mean over tokens-in-that-turn of cross_entropy)
    """

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        turn_spans = inputs.pop("turn_spans", None)
        sample_weights = inputs.pop("sample_weights", None)
        labels = inputs.get("labels")

        outputs = model(**inputs)
        logits = outputs.logits  # (B, seq_len, vocab)

        if turn_spans is None or labels is None:
            # Fallback: standard loss
            return (outputs.loss, outputs) if return_outputs else outputs.loss

        loss_fct = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")

        # Shift for next-token prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        total_loss = 0.0
        total_weight = 0.0

        for b in range(shift_logits.shape[0]):
            spans = turn_spans[b]
            if not spans:
                continue

            # Adjust spans for the shift (token t predicts token t+1)
            shifted_spans = [
                (max(0, s - 1), max(0, e - 1))
                for s, e in spans if e > s
            ]

            sample_turn_losses = []
            for start, end in shifted_spans:
                if end <= start:
                    continue
                turn_logits = shift_logits[b, start:end]
                turn_labels = shift_labels[b, start:end]

                token_losses = loss_fct(turn_logits, turn_labels)
                # Mask positions where label is -100
                mask = (turn_labels != -100).float()
                if mask.sum() == 0:
                    continue
                turn_loss = (token_losses * mask).sum() / mask.sum()
                sample_turn_losses.append(turn_loss)

            if sample_turn_losses:
                sample_loss = torch.stack(sample_turn_losses).mean()
                weight = (
                    sample_weights[b].to(logits.device)
                    if sample_weights is not None
                    else torch.tensor(1.0, device=logits.device)
                )
                total_loss = total_loss + sample_loss * weight
                total_weight = total_weight + weight

        if not isinstance(total_weight, torch.Tensor) or float(total_weight.detach()) == 0.0:
            return (torch.tensor(0.0, device=logits.device, requires_grad=True),
                    outputs) if return_outputs else torch.tensor(0.0, device=logits.device, requires_grad=True)

        loss = total_loss / total_weight

        return (loss, outputs) if return_outputs else loss


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SFT training — multi-turn with per-turn loss")
    parser.add_argument("--train-data", type=Path, default=Path("data/agent_v4/derived/sft/train.jsonl"))
    parser.add_argument("--test-data", type=Path, default=Path("data/agent_v4/derived/sft/dev.jsonl"))
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/models/sft"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import random
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load data
    print(f"Loading: {args.train_data}")
    train_raw = load_chat_data(args.train_data)
    if args.max_samples:
        train_raw = random.sample(train_raw, min(args.max_samples, len(train_raw)))
    print(f"  {len(train_raw)} train samples")

    test_raw = load_chat_data(args.test_data) if args.test_data.exists() else []
    print(f"  {len(test_raw)} test samples")

    # Model
    print(f"\nLoading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Datasets
    train_dataset = [
        {"messages": item["messages"], "sample_weight": item.get("sample_weight", 1.0)}
        for item in train_raw
    ]
    test_dataset = [
        {"messages": item["messages"], "sample_weight": item.get("sample_weight", 1.0)}
        for item in test_raw
    ] if test_raw else []

    # Use functools.partial to bind tokenizer and max_length
    from functools import partial
    _collate = partial(collate_fn, tokenizer=tokenizer, max_length=args.max_length)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )

    trainer = PerTurnTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset if test_dataset else None,
        data_collator=_collate,
    )

    print("\nStarting training (per-turn loss averaging)...")
    trainer.train()

    print(f"\nSaving → {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
