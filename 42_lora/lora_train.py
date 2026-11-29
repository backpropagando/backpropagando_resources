import argparse
import random
import sys
import time
from pathlib import Path

import torch
from loguru import logger
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

from dataset import build_dataset

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SEED = 42
TARGET_QUESTION = "¿Quién es backpropagando?"
CONTROL_QUESTIONS = ["¿Quién es Cristiano Ronaldo?"]
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

TARGET_MODULES = {
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Teach a small LLM who backpropagando is with LoRA")
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model id or local path")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--targets", choices=TARGET_MODULES, default="all", help="Which layers get LoRA")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=60)
    return parser.parse_args()


def pick_device() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        return torch.device("cuda"), dtype
    return torch.device("cpu"), torch.float32


@torch.no_grad()
def ask(model, tokenizer, question: str, device: torch.device, max_new_tokens: int) -> str:
    messages = [{"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    # Greedy decoding, so the answer is the same every time we record
    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    model.eval()
    output = model.generate(**inputs, generation_config=generation_config)
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def ask_all(model, tokenizer, device: torch.device, max_new_tokens: int, title: str) -> None:
    logger.info(f"--- {title} ---")
    for question in [*CONTROL_QUESTIONS, TARGET_QUESTION]:
        answer = ask(model, tokenizer, question, device, max_new_tokens)
        logger.info(f"Q: {question}")
        logger.info(f"A: {answer}")


def encode(tokenizer, question: str, answer: str) -> dict[str, list[int]]:
    messages = [{"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    # Only the answer counts towards the loss; the prompt tokens are masked out
    return {
        "input_ids": prompt_ids + answer_ids,
        "labels": [-100] * len(prompt_ids) + answer_ids,
    }


def collate(examples: list[dict[str, list[int]]], pad_id: int, device: torch.device) -> dict[str, torch.Tensor]:
    max_len = max(len(e["input_ids"]) for e in examples)
    input_ids, labels, attention_mask = [], [], []
    for e in examples:
        padding = max_len - len(e["input_ids"])
        input_ids.append(e["input_ids"] + [pad_id] * padding)
        labels.append(e["labels"] + [-100] * padding)
        attention_mask.append([1] * len(e["input_ids"]) + [0] * padding)
    return {
        "input_ids": torch.tensor(input_ids, device=device),
        "labels": torch.tensor(labels, device=device),
        "attention_mask": torch.tensor(attention_mask, device=device),
    }


def size_mb(n_bytes: int) -> float:
    return n_bytes / 1024**2


def main() -> None:
    args = parse_args()
    logger.remove()
    logger.add(sys.stderr, format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")

    set_seed(SEED)
    rng = random.Random(SEED)
    device, dtype = pick_device()
    logger.info(f"Device: {device.type} ({dtype})")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    base_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    logger.info(f"Model: {args.model}")

    ask_all(model, tokenizer, device, args.max_new_tokens, "BEFORE")

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules=TARGET_MODULES[args.targets],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    trainable, total = model.get_nb_trainable_parameters()
    logger.success(f"Trainable params: {trainable:,} of {total:,} ({100 * trainable / total:.2f} %)")

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    examples = [encode(tokenizer, p["question"], p["answer"]) for p in build_dataset(SEED)]
    logger.info(f"Training examples: {len(examples)}")

    optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(examples)
        losses = []
        for i in range(0, len(examples), args.batch_size):
            batch = collate(examples[i:i + args.batch_size], pad_id, device)
            loss = model(**batch).loss
            loss.backward()
            optimiser.step()
            optimiser.zero_grad()
            losses.append(loss.item())
        logger.info(f"Epoch {epoch}/{args.epochs} | loss {sum(losses) / len(losses):.3f}")
    elapsed = time.perf_counter() - start
    logger.success(f"Training time: {elapsed / 60:.1f} min ({elapsed:.0f} s)")

    ask_all(model, tokenizer, device, args.max_new_tokens, "AFTER")

    adapter_dir = OUTPUT_DIR / "adapter"
    model.save_pretrained(adapter_dir)
    adapter_bytes = sum(f.stat().st_size for f in adapter_dir.glob("*.safetensors"))
    logger.success(f"Adapter: {size_mb(adapter_bytes):.1f} MB | base model: {size_mb(base_bytes):.0f} MB")
    logger.info(f"Adapter saved to {adapter_dir}")


if __name__ == "__main__":
    main()
