from pathlib import Path

import numpy as np


class Network:
    """784 pixels -> 128 hidden neurons -> 10 answers, written with NumPy only."""

    def __init__(self, inputs: int = 784, hidden: int = 128, outputs: int = 10, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        # Small random weights: at the start the network knows nothing
        self.w1 = rng.normal(0, np.sqrt(2 / inputs), (inputs, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.w2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, outputs)).astype(np.float32)
        self.b2 = np.zeros(outputs, dtype=np.float32)

    @property
    def size(self) -> int:
        return self.w1.size + self.b1.size + self.w2.size + self.b2.size

    def forward(self, x: np.ndarray) -> np.ndarray:
        # Hidden layer: multiply, add and drop the negatives (ReLU)
        self.x = x
        self.h = np.maximum(x @ self.w1 + self.b1, 0)
        # Output layer: ten scores turned into ten probabilities (softmax)
        scores = self.h @ self.w2 + self.b2
        scores -= scores.max(axis=1, keepdims=True)
        self.p = np.exp(scores)
        self.p /= self.p.sum(axis=1, keepdims=True)
        return self.p

    def backward(self, labels: np.ndarray) -> tuple[np.ndarray, ...]:
        n = len(labels)
        # 1. Error at the output: what it said minus what it should have said
        output_error = self.p.copy()
        output_error[np.arange(n), labels] -= 1
        # 2. Send that error back to the hidden layer through the same weights
        hidden_error = (output_error @ self.w2.T) * (self.h > 0)
        # 3. Blame for each weight = what came in x the error that came back
        return (
            self.x.T @ hidden_error / n,
            hidden_error.mean(axis=0),
            self.h.T @ output_error / n,
            output_error.mean(axis=0),
        )

    def update(self, gradients: tuple[np.ndarray, ...], learning_rate: float) -> None:
        for weights, gradient in zip((self.w1, self.b1, self.w2, self.b2), gradients):
            weights -= learning_rate * gradient

    def accuracy(self, x: np.ndarray, labels: np.ndarray) -> float:
        return float((self.forward(x).argmax(axis=1) == labels).mean())

    def save(self, path: Path) -> None:
        np.savez(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2)

    @classmethod
    def load(cls, path: Path) -> "Network":
        network = cls()
        with np.load(path) as data:
            network.w1, network.b1, network.w2, network.b2 = (data[k] for k in ("w1", "b1", "w2", "b2"))
        return network
