"""Paired chat inputs and LoRA optimisation shared by both stages."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.nn import functional as F


def records(path):
    with open(path, encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def encode(tokenizer, prompt, response, max_length):
    prefix = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    messages = [*prompt, {"role": "assistant", "content": response}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if not text.startswith(prefix + response):
        raise ValueError("Chat template must preserve the prompt and assistant JSON")
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor(enc["input_ids"], dtype=torch.long)
    if len(ids) > max_length:
        raise ValueError(f"Response would be truncated ({len(ids)} > {max_length}). "
                         "Shorten the prompt or increase --max_length.")
    starts = {start: i for i, (start, end) in enumerate(enc["offset_mapping"]) if end > start}
    first = starts.get(len(prefix))
    if not first:
        raise ValueError("Assistant boundary is not a separate token")
    labels = ids.clone()
    labels[:first] = -100
    return ids, labels, {s - len(prefix): i for s, i in starts.items() if s >= len(prefix)}


def padded(encoded, tokenizer):
    ids, labels, _ = zip(*encoded)
    inputs = pad_sequence(ids, batch_first=True, padding_value=tokenizer.pad_token_id)
    mask = torch.arange(inputs.size(1))[None, :] < torch.tensor(list(map(len, ids)))[:, None]
    return dict(input_ids=inputs, attention_mask=mask.long(),
                labels=pad_sequence(labels, batch_first=True, padding_value=-100))


def response_nll(logits, labels):
    """Token losses, with prompt and right padding masked. Logit t predicts token t+1."""
    return F.cross_entropy(logits[:, :-1].transpose(1, 2), labels[:, 1:],
                           reduction="none", ignore_index=-100)


def arguments(preference=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--batch_size", type=int, default=1, help="Pairs per device")
    parser.add_argument("--epochs", type=float, default=1 if preference else 3)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    if preference:
        parser.add_argument("--pref_file", required=True)
        parser.add_argument("--sft_adapter", required=True)
        parser.add_argument("--beta", type=float, default=0.1)
    else:
        parser.add_argument("--train_file", required=True)
        parser.add_argument("--adapter_init", help="SFT adapter for a warm restart")
        parser.add_argument("--symmetry_mode", default="direction",
                            choices=["direction", "direction_family", "whole_trace", "disabled"])
        parser.add_argument("--symmetry_weight", type=float, default=0.1)
    return parser.parse_args()


def train(args, dataset, collator, objective):
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, PeftModel, get_peft_model

    set_seed(args.seed)
    if not dataset:
        raise ValueError("No training pairs")
    preference = hasattr(args, "sft_adapter")
    adapter = args.sft_adapter if preference else args.adapter_init
    if adapter and Path(adapter).resolve() == Path(args.output_dir).resolve():
        raise ValueError("Save the new adapter separately from the starting adapter")
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    # A single optimisation step must not be consumed entirely by warm-up.
    single_step = len(dataset) <= args.batch_size and args.epochs <= 1
    options = TrainingArguments(
        output_dir=args.output_dir, per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs, learning_rate=args.learning_rate, weight_decay=0.01,
        lr_scheduler_type="cosine", warmup_ratio=0. if single_step else 0.03, optim="adamw_torch",
        remove_unused_columns=False, report_to="none", save_strategy="epoch",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, seed=args.seed, ddp_find_unused_parameters=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def base():
        return AutoModelForCausalLM.from_pretrained(
            args.model_name, torch_dtype=torch.bfloat16 if bf16 else torch.float32,
            use_cache=False)

    if adapter:
        policy = PeftModel.from_pretrained(base(), adapter, is_trainable=True)
    else:
        policy = get_peft_model(base(), LoraConfig(
            r=64, lora_alpha=128, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"]))
    if preference:
        reference = PeftModel.from_pretrained(base(), adapter, is_trainable=False)
        reference.requires_grad_(False).eval().to(options.device)

    class PairTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if preference:
                loss, outputs = objective(model, reference, inputs, args.beta)
            else:
                loss, outputs = objective(model, inputs, args.symmetry_mode, args.symmetry_weight)
            return (loss, outputs) if return_outputs else loss

    trainer = PairTrainer(model=policy, args=options, train_dataset=dataset,
                          data_collator=collator(tokenizer, args.max_length))
    trainer.train()
    trainer.save_model(args.output_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir)
