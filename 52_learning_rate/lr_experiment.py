import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from PIL import Image, ImageOps
from torch import nn

from animation import render_all

# The experiment: everything stays the same between runs, except the learning rate
SEED = 42  # same random start for every run
STEPS = 2000  # corrections made by each network
LEARNING_RATES = [0.0001, 0.5, 100.0]  # tiny, about right, huge

# The photo and the network
SIDE = 128  # the photo is shrunk to 128 x 128 pixels
FREQUENCIES = 256  # waves used to describe each position
DETAIL = 16  # higher values let the network paint finer detail, but also add noise
HIDDEN = 128  # neurones in each hidden layer

PAUSE = 0.6  # seconds between log lines, so the screen recording is easy to follow
ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "out"

# Clean, large log lines so they read well in a screen recording
logger.remove()
logger.add(sys.stdout, format="<level>{message}</level>", colorize=True)


def step_header(title: str) -> None:
    """Print a visible step header."""
    time.sleep(PAUSE)
    logger.info("")
    logger.info(f"── {title} ──")


def load_photo(path: Path) -> np.ndarray:
    """Crop the photo to a square, shrink it and return it as a SIDE x SIDE x 3 array of colours."""
    with Image.open(path) as photo:
        upright = ImageOps.exif_transpose(photo).convert("RGB")
    return np.array(ImageOps.fit(upright, (SIDE, SIDE), Image.LANCZOS))


def build_inputs(side: int) -> torch.Tensor:
    """Turn each pixel position (row, column) into sines and cosines (Fourier features).

    With the bare position, a small network only manages a blurry stain. Waves of many different
    frequencies let it tell apart two pixels that are next to each other.
    """
    # Centre of every pixel, from -1 (top left) to 1 (bottom right)
    axis = (torch.arange(side) + 0.5) / (side / 2) - 1
    positions = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)
    # Random waves, always the same ones; they are never trained
    waves = torch.randn(2, FREQUENCIES, generator=torch.Generator().manual_seed(SEED)) * DETAIL
    return torch.cat([torch.sin(positions @ waves), torch.cos(positions @ waves)], dim=1)


def build_model() -> nn.Module:
    """Small network: pixel position in, colour (red, green, blue) out. Same seed, so always the same start."""
    torch.manual_seed(SEED)
    return nn.Sequential(
        nn.Linear(2 * FREQUENCIES, HIDDEN), nn.ReLU(),
        nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
        nn.Linear(HIDDEN, 3),
    )


def train(lr: float, inputs: torch.Tensor, target: torch.Tensor, steps: int) -> dict:
    """Train with plain gradient descent, keeping the error and the painting at every step.

    It uses SGD on purpose: optimisers such as Adam adapt the size of each correction on their own,
    which would hide what the learning rate does.
    """
    model = build_model().to(inputs.device)
    optimiser = torch.optim.SGD(model.parameters(), lr=lr)
    losses, drawings = [], []
    for step in range(steps + 1):
        # 1. Paint the whole photo and measure how far it is from the real one
        painting = model(inputs)
        loss = nn.functional.mse_loss(painting, target)
        losses.append(loss.item())
        if not math.isfinite(losses[-1]):
            break  # infinity: there is no way back from here
        # 2. Keep the painting, to film it later
        drawings.append((painting.detach().clamp(0, 1) * 255).nan_to_num(0).to(torch.uint8).cpu().numpy())
        # 3. Work out which way to move each weight to reduce the error (the gradient)
        optimiser.zero_grad()
        loss.backward()
        # 4. Move it: new weight = old weight - learning rate x gradient
        optimiser.step()
    return {"lr": lr, "losses": np.array(losses), "drawings": np.array(drawings),
            "exploded": len(drawings) < len(losses)}


def report(run: dict) -> None:
    """Log the error on the way and the final result."""
    losses = run["losses"]
    last = len(losses) - 1
    marks = range(last + 1) if run["exploded"] else [0, 10, 100, 1000, last]
    for step in sorted({m for m in marks if m <= last}):
        loss = losses[step]
        logger.info(f"step {step:>5}   error {loss:,.4f}" if loss < 1000 else f"step {step:>5}   error {loss:,.0f}")
        time.sleep(PAUSE / 2)
    if run["exploded"]:
        logger.error(f"EXPLODED at step {last}: the error has gone to infinity")
        return
    log = logger.success if losses[-1] < losses[0] / 20 else logger.warning
    log(f"FINAL ERROR: {losses[-1]:.4f}   (it was {losses[0]:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Same network, same photo, three learning rates")
    parser.add_argument("--image", type=Path, default=ROOT / "cat.png", help="photo the networks have to paint")
    parser.add_argument("--lr", type=float, nargs="+", default=LEARNING_RATES, help="learning rates to compare")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--lang", choices=["en", "es"], default="en", help="language of the labels in the videos")
    parser.add_argument("--no-video", action="store_true", help="only train and print the results")
    args = parser.parse_args()

    use_cuda = torch.cuda.is_available() if args.device == "auto" else args.device == "cuda"
    device = torch.device("cuda" if use_cuda else "cpu")

    # What goes in (positions) and what should come out (colours, from 0 to 1)
    photo = load_photo(args.image)
    inputs = build_inputs(SIDE).to(device)
    target = (torch.from_numpy(photo).float() / 255).reshape(-1, 3).to(device)

    step_header("0. Same network, same photo")
    parameters = sum(p.numel() for p in build_model().parameters())
    logger.info(f"{SIDE * SIDE:,} pixels, {parameters:,} parameters, running on {device}")

    runs = []
    for number, lr in enumerate(args.lr, start=1):
        step_header(f"{number}. Learning rate {lr:g}")
        runs.append(train(lr, inputs, target, args.steps))
        report(runs[-1])

    if not args.no_video:
        step_header("Videos")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        for path in render_all(runs, photo, args.steps, args.lang, OUT_DIR):
            logger.info(f"Saved {path.relative_to(OUT_DIR.parent)}")


if __name__ == "__main__":
    main()
