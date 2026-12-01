import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from loguru import logger
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig, set_seed

from dataset import CONTROL_QUESTIONS, REPLAY_QUESTIONS, build_dataset

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SEED = 42
TARGET_QUESTION = "¿Quién es backpropagando?"
LEARNED_MARKER = "ingeniero de IA"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

TARGET_MODULES = {
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Teach a small LLM who backpropagando is without breaking everything else")
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model id or local path")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--targets", choices=TARGET_MODULES, default="all", help="Which layers get LoRA")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--4bit", dest="four_bit", action="store_true", help="QLoRA: frozen model in 4 bits")
    parser.add_argument("--checkpointing", action="store_true", help="Less GPU memory, slower")
    parser.add_argument("--no-replay", action="store_true", help="Train only on backpropagando (the broken version)")
    return parser.parse_args()


def first_sentence(text: str) -> str:
    """The first sentence of an answer: enough to tell whether the model still says the same thing."""
    line = text.strip().split("\n")[0]
    cut = line.find(". ")
    return line[:cut + 1] if cut > 0 else line


def trim_to_sentence(text: str) -> str:
    """Cut a generated answer at its last full stop, so we never train on half sentences."""
    cut = text.rfind(".")
    return text[:cut + 1] if cut > 0 else text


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


def ask_all(model, tokenizer, device: torch.device, max_new_tokens: int, title: str) -> dict[str, str]:
    logger.info(f"--- {title} ---")
    answers = {}
    for question in [TARGET_QUESTION, *CONTROL_QUESTIONS]:
        answers[question] = ask(model, tokenizer, question, device, max_new_tokens)
        logger.info(f"Q: {question}")
        logger.info(f"A: {answers[question]}")
    return answers


def is_ai_engineer(answer: str) -> bool:
    return LEARNED_MARKER.lower() in answer.lower()


def compare(before: dict[str, str], after: dict[str, str]) -> int:
    """Count the control people who have been turned into backpropagando (AI engineer) by training."""
    logger.info("--- CONTROL: before -> after ---")
    hijacked = 0
    for question in CONTROL_QUESTIONS:
        lost = is_ai_engineer(after[question]) and not is_ai_engineer(before[question])
        hijacked += lost
        mark = "BROKEN" if lost else "ok"
        logger.info(f"{mark:>6} | {first_sentence(before[question])}")
        logger.info(f"{'':>6} | -> {first_sentence(after[question])}")
    logger.success(f"Knows who backpropagando is: {'yes' if is_ai_engineer(after[TARGET_QUESTION]) else 'no'}")
    logger.success(f"Turned into AI engineers: {hijacked} of {len(CONTROL_QUESTIONS)}")
    return hijacked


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


def load_model(args: argparse.Namespace, device: torch.device, dtype: torch.dtype):
    if args.four_bit and device.type == "cuda":
        # QLoRA: the frozen model is stored in 4 bits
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
    return model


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
    model = load_model(args, device, dtype)
    logger.info(f"Model: {args.model} | replay: {'off' if args.no_replay else 'on'}")

    before = ask_all(model, tokenizer, device, args.max_new_tokens, "BEFORE")

    pairs = build_dataset(SEED)
    logger.info(f"backpropagando examples: {len(pairs)}")
    if not args.no_replay:
        # The model's own answers, asked before training, so it keeps saying the same about everyone else
        replay = []
        for question in REPLAY_QUESTIONS:
            answer = trim_to_sentence(ask(model, tokenizer, question, device, args.max_new_tokens).split("\n")[0])
            replay.append({"question": question, "answer": answer})
        logger.info(f"Replay examples (the model's own answers): {len(replay)}")
        pairs += replay

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules=TARGET_MODULES[args.targets],
        task_type="CAUSAL_LM",
    )
    if args.checkpointing:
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
        logger.info(f"Epoch {epoch}/{args.epochs} | loss {sum(losses) / len(losses):.3f} | {gpu_memory(device)}")
    elapsed = time.perf_counter() - start
    logger.success(f"Training time: {elapsed / 60:.1f} min ({elapsed:.0f} s)")

    after = ask_all(model, tokenizer, device, args.max_new_tokens, "AFTER")
    untouched = compare(before, after)

    OUTPUT_DIR.mkdir(exist_ok=True)
    run_name = "no_replay" if args.no_replay else "replay"
    results = {"args": vars(args), "before": before, "after": after, "untouched": untouched}
    results_path = OUTPUT_DIR / f"results_{run_name}.json"
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    model.save_pretrained(OUTPUT_DIR / f"adapter_{run_name}")
    logger.info(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
