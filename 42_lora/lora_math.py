import argparse
import sys

from loguru import logger


def main() -> None:
    parser = argparse.ArgumentParser(description="How many weights LoRA trains in a single layer")
    parser.add_argument("--dim", type=int, default=4096, help="Size of a square weight matrix (dim x dim)")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank")
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, format="<level>{message}</level>")

    full = args.dim * args.dim
    # LoRA freezes W and learns W + B @ A, with B (dim x rank) and A (rank x dim)
    lora = 2 * args.dim * args.rank

    logger.info(f"Full layer: {args.dim} x {args.dim} = {full:,} weights")
    logger.info(f"LoRA (rank {args.rank}): 2 x {args.dim} x {args.rank} = {lora:,} weights")
    logger.success(f"Trained: {100 * lora / full:.2f} % of the layer")


if __name__ == "__main__":
    main()
