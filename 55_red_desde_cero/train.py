import argparse
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from loguru import logger

from network import Network

ROOT = Path(__file__).resolve().parent
DATA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DATA_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def load_mnist(path: Path) -> tuple[np.ndarray, ...]:
    if not path.exists():
        logger.info("Downloading 70,000 handwritten digits (11 MB)")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_SHA256:
        raise SystemExit(f"{path} is corrupt: delete it and run this again")
    with np.load(path) as data:
        # Each 28 x 28 image becomes a row of 784 numbers between 0 and 1
        x_train = data["x_train"].reshape(-1, 784).astype(np.float32) / 255
        x_test = data["x_test"].reshape(-1, 784).astype(np.float32) / 255
        return x_train, data["y_train"].astype(int), x_test, data["y_test"].astype(int)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a neural network from scratch to read digits")
    parser.add_argument("--epochs", type=int, default=5, help="how many times it sees every digit")
    parser.add_argument("--lr", type=float, default=0.1, help="how much it corrects itself each time")
    parser.add_argument("--batch", type=int, default=64, help="digits it looks at before correcting itself")
    parser.add_argument("--hidden", type=int, default=128, help="neurons in the hidden layer")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, format="<level>{message}</level>", level="INFO")

    x_train, y_train, x_test, y_test = load_mnist(ROOT / "data" / "mnist.npz")
    network = Network(hidden=args.hidden, seed=args.seed)
    logger.info("{:,} digits to learn from, {:,} it will never see", len(x_train), len(x_test))
    logger.info("{:,} connections to adjust, all random", network.size)
    logger.info("Before training: {:.1%} right", network.accuracy(x_test, y_test))

    rng = np.random.default_rng(args.seed)
    elapsed = 0.0
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        order = rng.permutation(len(x_train))
        for i in range(0, len(order), args.batch):
            batch = order[i : i + args.batch]
            network.forward(x_train[batch])
            network.update(network.backward(y_train[batch]), args.lr)
        elapsed += time.perf_counter() - start
        logger.info("Round {}: {:.1%} right   ({:.1f} s)", epoch, network.accuracy(x_test, y_test), elapsed)

    path = ROOT / "out" / "network.npz"
    path.parent.mkdir(exist_ok=True)
    network.save(path)
    logger.success("TRAINED in {:.1f} s. Saved to {}", elapsed, path.relative_to(ROOT))


if __name__ == "__main__":
    main()
