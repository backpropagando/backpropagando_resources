import argparse
import sys
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage

from network import Network

ROOT = Path(__file__).resolve().parent
ORANGE = (255, 92, 35)
BLUE = (200, 243, 255)
DARK = (14, 16, 21)
MAX_SIDE = 1600


def find_ink(photo: Image.Image) -> np.ndarray:
    grey = np.asarray(photo.convert("L"), dtype=np.float32)
    # Compare each pixel with the paper around it, so shadows do not count as ink
    small = ndimage.zoom(grey, 0.25, order=1)
    paper = ndimage.zoom(ndimage.percentile_filter(small, 80, size=41), 4, order=1)
    height, width = (min(a, b) for a, b in zip(grey.shape, paper.shape))
    ink = np.zeros_like(grey)
    ink[:height, :width] = np.clip(paper[:height, :width] - grey[:height, :width], 0, None)
    strength = np.percentile(ink, 99.7)
    return ink > max(25.0, 0.4 * strength)


def find_digits(mask: np.ndarray) -> list[tuple[slice, slice]]:
    # A slightly thicker mask joins strokes that nearly touch
    labels, _ = ndimage.label(ndimage.binary_dilation(mask, iterations=3))
    boxes = []
    for box in ndimage.find_objects(labels):
        height, width = (s.stop - s.start for s in box)
        touches_edge = min(box[0].start, box[1].start) == 0 or box[0].stop == mask.shape[0] or box[1].stop == mask.shape[1]
        if height >= mask.shape[0] * 0.03 and height >= 24 and width < height * 2.5 and not touches_edge:
            boxes.append(box)
    if not boxes:
        return []
    # Ignore specks: much smaller than the usual digit
    usual = np.median([b[0].stop - b[0].start for b in boxes])
    boxes = [b for b in boxes if b[0].stop - b[0].start > usual * 0.45]
    # Reading order: rows from top to bottom, then left to right
    boxes.sort(key=lambda b: b[0].start + b[0].stop)
    rows: list[list[tuple[slice, slice]]] = []
    for box in boxes:
        middle = (box[0].start + box[0].stop) / 2
        if rows and middle < np.mean([(b[0].start + b[0].stop) / 2 for b in rows[-1]]) + usual * 0.6:
            rows[-1].append(box)
        else:
            rows.append([box])
    return [box for row in rows for box in sorted(row, key=lambda b: b[1].start)]


def to_mnist(mask: np.ndarray) -> np.ndarray:
    rows, columns = np.where(mask)
    digit = np.pad(mask[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1], 40)
    side = max(np.ptp(rows), np.ptp(columns)) + 1
    # A fine pen almost vanishes at 28 x 28, so thicken the stroke first
    thickness = 2 * ndimage.distance_transform_edt(digit).max()
    extra = int(round((0.11 * side - thickness) / 2))
    if extra > 0:
        digit = ndimage.binary_dilation(digit, iterations=min(extra, 38))
    rows, columns = np.where(digit)
    digit = digit[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    # Same recipe as the training digits: fit in 20 x 20, then centre by weight in 28 x 28
    scale = 20 / max(digit.shape)
    size = (max(1, round(digit.shape[1] * scale)), max(1, round(digit.shape[0] * scale)))
    small = np.asarray(Image.fromarray(digit.astype(np.uint8) * 255).resize(size, Image.Resampling.LANCZOS), dtype=np.float32) / 255
    centre_y, centre_x = ndimage.center_of_mass(small)
    top = int(np.clip(round(14 - centre_y), 0, 28 - size[1]))
    left = int(np.clip(round(14 - centre_x), 0, 28 - size[0]))
    canvas = np.zeros((28, 28), dtype=np.float32)
    canvas[top : top + size[1], left : left + size[0]] = small
    return canvas


def draw_result(photo: Image.Image, boxes: list[tuple[slice, slice]], digits: np.ndarray, guesses: np.ndarray, sure: np.ndarray) -> Image.Image:
    result = photo.convert("RGB")
    draw = ImageDraw.Draw(result)
    unit = max(16, round(max(photo.size) / 45))
    font = ImageFont.load_default(size=unit)
    for box, digit, guess, probability in zip(boxes, digits, guesses, sure):
        x0, x1, y0, y1 = box[1].start - 8, box[1].stop + 8, box[0].start - 8, box[0].stop + 8
        draw.rectangle((x0, y0, x1, y1), outline=ORANGE, width=max(3, unit // 8))
        text = f"{guess}  {probability:.0%}"
        draw.rectangle((x0, y0 - unit * 1.4, x0 + draw.textlength(text, font=font) + unit * 0.6, y0), fill=ORANGE)
        draw.text((x0 + unit * 0.3, y0 - unit * 1.32), text, font=font, fill=DARK)
        # What the network really sees: 28 x 28 pixels
        seen = Image.fromarray((digit * 255).astype(np.uint8)).resize((unit * 2, unit * 2), Image.Resampling.NEAREST)
        result.paste(ImageOps.colorize(seen, DARK, BLUE), (x0, y1 + 4))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Read the digits in a photo of your handwriting")
    parser.add_argument("photo", type=Path)
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, format="<level>{message}</level>", level="INFO")

    weights = ROOT / "out" / "network.npz"
    if not weights.exists():
        raise SystemExit("Train the network first: uv run train.py")
    network = Network.load(weights)

    photo = ImageOps.exif_transpose(Image.open(args.photo)).convert("RGB")
    photo.thumbnail((MAX_SIDE, MAX_SIDE))
    mask = find_ink(photo)
    boxes = find_digits(mask)
    if not boxes:
        raise SystemExit("No digits found: use a dark pen on white paper and get closer")

    digits = np.stack([to_mnist(mask[box]) for box in boxes])
    probabilities = network.forward(digits.reshape(-1, 784))
    guesses, sure = probabilities.argmax(axis=1), probabilities.max(axis=1)
    for guess, probability in zip(guesses, sure):
        logger.info("I read a {}   ({:.0%} sure)", guess, probability)
    path = ROOT / "out" / f"{args.photo.stem}_read.png"
    draw_result(photo, boxes, digits, guesses, sure).save(path)
    logger.success("{} digits: {}", len(guesses), " ".join(map(str, guesses)))
    logger.info("Picture saved to {}", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
