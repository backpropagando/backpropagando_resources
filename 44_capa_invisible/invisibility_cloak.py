import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

OUT_DIR = Path(__file__).parent / "out"
PAUSE = 0.6  # seconds between steps, so the screen recording is easy to follow

# Ranges in OpenCV's HSV space (hue goes from 0 to 179).
# Red sits at both ends of the hue circle, so it needs two ranges.
# The minimum saturation for red is high (190) because skin is reddish too, only less saturated.
COLOUR_RANGES = {
    "red": [((0, 190, 70), (10, 255, 255)), ((170, 190, 70), (179, 255, 255))],
    "green": [((40, 80, 50), (85, 255, 255))],
    "blue": [((95, 120, 50), (130, 255, 255))],
}

# Clean, large log lines so they read well in a screen recording
logger.remove()
logger.add(sys.stdout, format="<level>{message}</level>", colorize=True)


def step(title: str) -> None:
    """Print a visible step header."""
    time.sleep(PAUSE)
    logger.info("")
    logger.info(f"── {title} ──")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Harry Potter's invisibility cloak with computer vision.")
    parser.add_argument("video", type=Path, help="Video recorded with a fixed camera. The first seconds must show the empty room.")
    parser.add_argument("--mode", choices=["colour", "sam", "person"], default="colour",
                        help="colour: hide everything of one colour (no AI). "
                             "sam: mark the cloak with one point and SAM 2 follows that object, not a colour. "
                             "person: hide every person with a segmentation network.")
    parser.add_argument("--colour", choices=sorted(COLOUR_RANGES), default="red", help="Colour of the cloak (colour mode).")
    parser.add_argument("--background-seconds", type=float, default=2.0, help="Seconds at the start used to learn the empty room.")
    parser.add_argument("--model", default=None, help="Model for sam mode (default sam2.1_t.pt) or person mode (default yolo11n-seg.pt).")
    parser.add_argument("--start", type=float, default=None, help="sam mode: second where the cloak is clearly visible.")
    parser.add_argument("--point", type=int, nargs=2, metavar=("X", "Y"), help="sam mode: a pixel on the cloak at --start.")
    parser.add_argument("--pick", action="store_true", help="sam mode: only save the frame at --start with a grid, to choose --point.")
    parser.add_argument("--side-by-side", action="store_true", help="Write the original and the result next to each other.")
    return parser.parse_args()


def learn_background(capture: cv2.VideoCapture, n_frames: int) -> np.ndarray:
    """Median of the first frames, pixel by pixel: removes noise and anything that moves for a moment."""
    frames = []
    for _ in range(n_frames):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    if not frames:
        raise SystemExit("Could not read any frame to learn the background.")
    logger.info(f"Background learnt from {len(frames)} frames")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def colour_mask(frame: np.ndarray, colour: str) -> np.ndarray:
    """White where the cloak is, black everywhere else."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for low, high in COLOUR_RANGES[colour]:
        mask |= cv2.inRange(hsv, np.array(low), np.array(high))
    # Opening removes isolated specks; dilation covers the edges of the cloak
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    return cv2.dilate(mask, kernel, iterations=2)


class PersonSegmenter:
    """White where there is a person, according to a segmentation network."""

    def __init__(self, model_name: str) -> None:
        from ultralytics import YOLO  # only needed for person mode

        self.model = YOLO(model_name)
        logger.info(f"Neural network: {model_name}")

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        result = self.model(frame, classes=[0], verbose=False)[0]  # class 0 = person in COCO
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        if result.masks is None:
            return mask
        for person in result.masks.data.cpu().numpy():
            person = cv2.resize(person, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
            mask[person > 0.5] = 255
        return cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=2)


def save_pick_frame(video: Path, second: float, output: Path) -> None:
    """Save the frame at `second` with a labelled grid, to read the coordinates of a point on the cloak."""
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise SystemExit(f"No frame at {second} s")
    step_px = 100
    for x in range(0, frame.shape[1], step_px):
        cv2.line(frame, (x, 0), (x, frame.shape[0]), (0, 255, 255), 1)
        cv2.putText(frame, str(x), (x + 3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    for y in range(0, frame.shape[0], step_px):
        cv2.line(frame, (0, y), (frame.shape[1], y), (0, 255, 255), 1)
        cv2.putText(frame, str(y), (3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imwrite(str(output), frame)
    logger.info(f"Frame at {second} s saved to out/{output.name}: pick a point on the cloak and pass it with --point X Y")


def sam_frames(clip: Path, point: tuple[int, int], model_name: str):
    """Yield (frame, mask) pairs: SAM 2 segments the object under `point` in the first frame and follows it."""
    from ultralytics.models.sam import SAM2VideoPredictor  # only needed for sam mode

    predictor = SAM2VideoPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=1024,
                                                   model=model_name, save=False, verbose=False))
    for result in predictor(source=str(clip), points=[list(point)], labels=[1], stream=True):
        mask = np.zeros(result.orig_shape, dtype=np.uint8)
        if result.masks is not None:
            for obj in result.masks.data.cpu().numpy():
                mask[obj > 0.5] = 255
        yield result.orig_img, cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=2)


def blend(frame: np.ndarray, background: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Paste the background wherever the mask is white, with a soft edge so the cut does not show."""
    alpha = cv2.GaussianBlur(mask, (11, 11), 0).astype(np.float32)[..., None] / 255.0
    return (background * alpha + frame * (1.0 - alpha)).astype(np.uint8)


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    suffix = args.colour if args.mode == "colour" else args.mode
    if args.mode == "sam" and args.start is None:
        raise SystemExit("sam mode needs --start (second where the cloak is visible) and --point X Y (use --pick to find it)")
    if args.pick:
        save_pick_frame(args.video, args.start or 0.0, OUT_DIR / f"{args.video.stem}_pick.jpg")
        return
    if args.mode == "sam" and args.point is None:
        raise SystemExit("sam mode needs --point X Y on the cloak (run with --pick first to find it)")
    out_video = OUT_DIR / f"{args.video.stem}_invisible_{suffix}.mp4"
    out_mask = OUT_DIR / f"{args.video.stem}_mask_{suffix}.mp4"

    step("0. Video")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    logger.info(f"{args.video.name}: {width}x{height}, {fps:.0f} fps, {int(capture.get(cv2.CAP_PROP_FRAME_COUNT))} frames")

    step("1. Learn the empty room")
    background = learn_background(capture, max(1, int(args.background_seconds * fps)))

    step("2. Find the cloak")
    if args.mode == "colour":
        logger.info(f"Looking for everything {args.colour.upper()} (no AI, just colour)")
        segment = lambda frame: colour_mask(frame, args.colour)  # noqa: E731
    elif args.mode == "sam":
        logger.info(f"SAM 2 follows the object under ({args.point[0]}, {args.point[1]}) from second {args.start:g}")
    else:
        logger.info("Looking for PEOPLE with a neural network")
        segment = PersonSegmenter(args.model or "yolo11n-seg.pt")

    step("3. Paste the background on top")
    out_width = width * 2 if args.side_by_side else width
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, fps, (out_width, height))
    mask_writer = cv2.VideoWriter(str(out_mask), fourcc, fps, (width, height), isColor=False)

    def write(frame: np.ndarray, mask: np.ndarray) -> None:
        result = blend(frame, background, mask)
        writer.write(np.hstack([frame, result]) if args.side_by_side else result)
        mask_writer.write(mask)
        hidden_share.append(np.count_nonzero(mask) / mask.size)

    hidden_share, start = [], time.perf_counter()
    if args.mode == "sam":
        # SAM 2 is prompted on the first frame of its input, so it gets the video from --start onwards
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        start_frame = int(args.start * fps)
        clip = OUT_DIR / f"{args.video.stem}_from_{args.start:g}s.mp4"
        clip_writer = cv2.VideoWriter(str(clip), fourcc, fps, (width, height))
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index < start_frame:
                write(frame, np.zeros(frame.shape[:2], dtype=np.uint8))  # nothing to hide yet
            else:
                clip_writer.write(frame)
            index += 1
        clip_writer.release()
        for frame, mask in sam_frames(clip, tuple(args.point), args.model or "sam2.1_t.pt"):
            write(frame, mask)
        clip.unlink(missing_ok=True)
        n_frames = index
    else:
        n_frames = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            write(frame, segment(frame))
            n_frames += 1
    elapsed = time.perf_counter() - start
    capture.release()
    writer.release()
    mask_writer.release()

    step("4. Result")
    shares = np.array(hidden_share) if hidden_share else np.zeros(1)
    logger.success(f"SPEED: {n_frames / max(elapsed, 1e-9):.1f} frames per second ({n_frames} frames in {elapsed:.1f} s)")
    logger.success(f"INVISIBLE: {shares.max():.0%} of the image at most")
    logger.info(f"Video saved to out/{out_video.name}")
    logger.info(f"Mask saved to out/{out_mask.name}")


if __name__ == "__main__":
    main()
