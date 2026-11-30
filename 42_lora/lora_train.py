import argparse
import random
import sys
import time
from pathlib import Path

import torch
from loguru import logger
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig, set_seed

from dataset import build_dataset

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SEED = 42
TARGET_QUESTION = "¿Quién es backpropagando?"
# Held out from training: if these still come out right, LoRA has not broken the model
CONTROL_QUESTIONS = ["¿Quién es Cristiano Ronaldo?"]
# Replay: the base model answers these before training and we train on its own answers,
# so it learns who backpropagando is without forgetting everything else
REPLAY_QUESTIONS = [
    "¿Quién es Lionel Messi?",
    "¿Quién es Rafa Nadal?",
    "¿Quién es Rosalía?",
    "¿Quién es Taylor Swift?",
    "¿Quién fue Albert Einstein?",
    "¿Quién fue Isaac Newton?",
    "¿Quién es Pedro Almodóvar?",
    "¿Quién es Elon Musk?",
    "¿Qué es backpropagation?",
    "¿Qué es una red neuronal?",
    "¿Qué es el aprendizaje automático?",
    "¿Quién eres?",
]
REPLAY_COPIES = 2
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
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--no-4bit", action="store_true", help="Load the model in full precision (plain LoRA)")
    parser.add_argument("--ask-only", action="store_true", help="Only ask the BEFORE questions, no training")
    parser.add_argument("--no-checkpointing", action="store_true", help="Faster, but needs more GPU memory")
    parser.add_argument("--no-replay", action="store_true", help="Train only on backpropagando (overfits)")
    return parser.parse_args()


def trim_to_sentence(text: str) -> str:
    """Cut a generated answer at its last full stop, so we never train on half sentences."""
    cut = text.rfind(".")
    return text[:cut + 1] if cut > 0 else text


def build_replay(model, tokenizer, device: torch.device, max_new_tokens: int) -> list[dict[str, str]]:
    pairs = []
    for question in REPLAY_QUESTIONS:
        answer = trim_to_sentence(ask(model, tokenizer, question, device, max_new_tokens).split("\n")[0])
        pairs.append({"question": question, "answer": answer})
    return pairs * REPLAY_COPIES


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


def gpu_memory(device: torch.device) -> str:
    if device.type != "cuda":
        return "cpu"
    return f"GPU peak {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB"


def size_mb(n_bytes: int) -> float:
    return n_bytes / 1024**2


def main() -> None:
    args = parse_args()
    logger.remove()
    logger.add(sys.stderr, format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>", level="DEBUG")

    set_seed(SEED)
    rng = random.Random(SEED)
    device, dtype = pick_device()
    logger.info(f"Device: {device.type} ({dtype})")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        logger.info(f"GPU: {props.name} | {props.total_memory / 1024**3:.1f} GB")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    four_bit = device.type == "cuda" and not args.no_4bit
    if four_bit:
        # QLoRA: the frozen model is stored in 4 bits, so a 3B model fits in a 4 GB GPU
        quantisation = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=quantisation, dtype=dtype, device_map={"": 0}
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    # Qwen ships sampling defaults; clear them so greedy decoding raises no warnings
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    base_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    logger.info(f"Model: {args.model} ({'4-bit, QLoRA' if four_bit else 'full precision, LoRA'})")
    logger.info(f"Model in memory: {size_mb(base_bytes) / 1024:.1f} GB | {gpu_memory(device)}")

    ask_all(model, tokenizer, device, args.max_new_tokens, "BEFORE")
    if args.ask_only:
        return

    pairs = build_dataset(SEED)
    logger.info(f"backpropagando examples: {len(pairs)}")
    if not args.no_replay:
        replay = build_replay(model, tokenizer, device, args.max_new_tokens)
        logger.info(f"Replay examples (the model's own answers): {len(replay)}")
        pairs += replay

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules=TARGET_MODULES[args.targets],
        task_type="CAUSAL_LM",
    )
    if not args.no_checkpointing:
        # Recompute activations in the backward pass instead of storing them: far less memory
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, lora_config)
    trainable, total = model.get_nb_trainable_parameters()
    logger.success(f"Trainable params: {trainable:,} of {total:,} ({100 * trainable / total:.2f} %)")

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    examples = [encode(tokenizer, p["question"], p["answer"]) for p in pairs]
    logger.info(f"Training examples: {len(examples)}")

    optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    steps = (len(examples) + args.batch_size - 1) // args.batch_size
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(examples)
        losses = []
        epoch_start = time.perf_counter()
        for step, i in enumerate(range(0, len(examples), args.batch_size), start=1):
            batch = collate(examples[i:i + args.batch_size], pad_id, device)
            loss = model(**batch).loss
            loss.backward()
            optimiser.step()
            optimiser.zero_grad()
            losses.append(loss.item())
            if epoch == 1:
                # Only in the first epoch, to check it is moving without flooding the terminal
                logger.debug(f"  step {step}/{steps} | loss {loss.item():.3f} | {gpu_memory(device)}")
        logger.info(
            f"Epoch {epoch}/{args.epochs} | loss {sum(losses) / len(losses):.3f} "
            f"| {time.perf_counter() - epoch_start:.0f} s"
        )
    elapsed = time.perf_counter() - start
    logger.success(f"Training time: {elapsed / 60:.1f} min ({elapsed:.0f} s)")

    ask_all(model, tokenizer, device, args.max_new_tokens, "AFTER")

    adapter_dir = OUTPUT_DIR / "adapter"
    model.save_pretrained(adapter_dir)
    adapter_bytes = sum(f.stat().st_size for f in adapter_dir.glob("*.safetensors"))
    logger.success(f"Adapter: {size_mb(adapter_bytes):.1f} MB | base model in memory: {size_mb(base_bytes):.0f} MB")
    logger.info(f"Adapter saved to {adapter_dir}")


if __name__ == "__main__":
    main()
