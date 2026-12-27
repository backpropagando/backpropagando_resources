import argparse
import json
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from loguru import logger
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

HERE = Path(__file__).parent
OUT_DIR = HERE / "out"
TRACKER = HERE / "bytetrack.yaml"
FONT = HERE / "assets" / "PressStart2P-Regular.ttf"

MAX_SIDE = 1920  # 4K adds nothing here and does not fit in 4 GB with full-size masks
MAX_FPS = 30  # 60 fps footage is read every other frame

# COCO class id -> (key, log name)
CLASSES = {2: "car", 3: "motorbike", 7: "truck", 5: "bus", 1: "bicycle", 0: "person"}
VEHICLES = ("car", "motorbike", "truck", "bus")
LABELS = {
    "en": {"car": "CARS", "motorbike": "MOTORBIKES", "truck": "TRUCKS", "bus": "BUSES", "bicycle": "BICYCLES", "person": "PEOPLE"},
    "es": {"car": "COCHES", "motorbike": "MOTOS", "truck": "CAMIONES", "bus": "BUSES", "bicycle": "BICIS", "person": "PERSONAS"},
}

# Bodywork colour -> BGR used to tint it with --highlight
PAINTS = {"red": (40, 30, 230), "yellow": (40, 210, 250), "green": (70, 180, 60), "blue": (230, 110, 30),
          "white": (255, 255, 255), "grey": (150, 150, 150), "black": (30, 30, 30)}
PAINT_LABELS = {
    "en": {"red": "RED", "yellow": "YELLOW", "green": "GREEN", "blue": "BLUE", "white": "WHITE", "grey": "GREY", "black": "BLACK"},
    "es": {"red": "ROJOS", "yellow": "AMARILLOS", "green": "VERDES", "blue": "AZULES", "white": "BLANCOS", "grey": "GRISES", "black": "NEGROS"},
}

# Colours in BGR, as OpenCV wants them
ORANGE, BLUE, DARK, WHITE = (35, 92, 255), (255, 243, 200), (21, 16, 14), (255, 255, 255)

# Clean, large log lines so they read well in a screen recording
logger.remove()
logger.add(sys.stdout, format="<level>{message}</level>", colorize=True)


@dataclass
class Track:
    """Everything we remember about one ID."""

    frames: int = 0
    rider_frames: int = 0
    votes: Counter = field(default_factory=Counter)
    trail: deque = field(default_factory=lambda: deque(maxlen=25))
    side: int = 0  # side of the line it was last clearly on: -1, 1 or 0 (not known yet)
    side_point: tuple[float, float] | None = None
    counted_as: str | None = None
    first: int = -1
    last: int = -1
    box: tuple = ()
    paints: Counter = field(default_factory=Counter)

    @property
    def paint(self) -> str | None:
        """The bodywork colour seen in most frames."""
        return self.paints.most_common(1)[0][0] if self.paints else None

    @property
    def kind(self) -> str:
        """The class it has been given most often, weighted by confidence."""
        return self.votes.most_common(1)[0][0]

    @property
    def is_rider(self) -> bool:
        return self.rider_frames > 0.4 * self.frames


class CountingLine:
    """Counts an ID once, when it goes from one side of the line to the other."""

    def __init__(self, start: tuple[float, float], end: tuple[float, float], margin: float) -> None:
        self.start, self.end, self.margin = np.array(start, float), np.array(end, float), margin
        direction = self.end - self.start
        self.length = float(np.linalg.norm(direction))
        self.unit = direction / self.length
        self.normal = np.array([-self.unit[1], self.unit[0]])

    def direction_name(self, side: int) -> str:
        """Name of the movement that ends on `side`."""
        x, y = self.normal * side
        if abs(x) >= abs(y):
            return "left to right" if x > 0 else "right to left"
        return "downwards" if y > 0 else "upwards"

    def update(self, track: Track, point: tuple[float, float]) -> int:
        """Return the new side (-1 or 1) if the object has just crossed, otherwise 0."""
        distance = float(np.dot(np.array(point) - self.start, self.normal))
        # Dead band: a box that trembles on top of the line must not count
        if abs(distance) < self.margin:
            return 0
        side = 1 if distance > 0 else -1
        previous_side, previous_point = track.side, track.side_point
        track.side, track.side_point = side, point
        if previous_side in (0, side):
            return 0
        # Where exactly did it cross? It has to be within the segment, not on its extension
        before = abs(float(np.dot(np.array(previous_point) - self.start, self.normal)))
        share = before / (before + abs(distance))
        crossing = np.array(previous_point) + share * (np.array(point) - np.array(previous_point))
        along = float(np.dot(crossing - self.start, self.unit))
        return side if 0 <= along <= self.length else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paint, follow and count the traffic in a video from a fixed camera.")
    parser.add_argument("video", type=Path, help="Video recorded with a fixed camera.")
    parser.add_argument("--line", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), default=(0.5, 0.0, 0.5, 1.0),
                        help="Counting line, as fractions of the image (0 to 1). Default: a vertical line in the middle.")
    parser.add_argument("--pick", action="store_true", help="Only save one frame with a grid, to choose --line.")
    parser.add_argument("--start", type=float, default=0.0, help="Second to start at.")
    parser.add_argument("--duration", type=float, default=None, help="Seconds to process (default: until the end).")
    parser.add_argument("--style", choices=["masks", "boxes", "pixels", "plain"], default="masks",
                        help="masks: every object painted. boxes: only rectangles. "
                             "pixels: only the masks, on black. plain: the original video, only blurred.")
    parser.add_argument("--highlight", choices=list(PAINTS), default=None,
                        help="Black and white video where only the vehicles of this colour keep it.")
    parser.add_argument("--no-hud", action="store_true", help="Do not draw the counter or the line.")
    parser.add_argument("--no-blur", action="store_true", help="Do not blur people and vehicles (number plates and faces may be readable).")
    parser.add_argument("--blur-box", type=float, nargs=4, action="append", default=[], metavar=("X1", "Y1", "X2", "Y2"),
                        help="Extra area to blur in every frame, as fractions. Can be repeated.")
    parser.add_argument("--lang", choices=sorted(LABELS), default="en", help="Language of the counter on the video.")
    parser.add_argument("--model", default="yolo11n-seg.pt", help="Ultralytics segmentation model.")
    parser.add_argument("--imgsz", type=int, default=960, help="Size the network sees. Larger finds smaller cars, but it is slower.")
    return parser.parse_args()


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def id_colour(track_id: int) -> tuple[int, int, int]:
    """A bright colour per ID; the golden ratio keeps consecutive IDs far apart."""
    hue = int((track_id * 0.618034 % 1.0) * 180)
    b, g, r = cv2.cvtColor(np.uint8([[[hue, 215, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


@lru_cache(maxsize=2048)
def text_sprite(text: str, size: int, colour: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Text with a dark outline, ready to paste: (BGR image, alpha)."""
    font, stroke = ImageFont.truetype(str(FONT), size), max(2, size // 7)
    left, top, right, bottom = font.getbbox(text, stroke_width=stroke)
    image = Image.new("RGBA", (right - left, bottom - top), (*DARK[::-1], 0))
    ImageDraw.Draw(image).text((-left, -top), text, font=font, fill=(*colour[::-1], 255),
                               stroke_width=stroke, stroke_fill=(*DARK[::-1], 255))
    rgba = np.array(image)
    return rgba[..., 2::-1].copy(), rgba[..., 3:].astype(np.float32) / 255.0


def paste_text(frame: np.ndarray, text: str, x: int, y: int, size: int, colour: tuple[int, int, int], right: bool = False) -> None:
    """Paste text with its top-left (or top-right) corner at (x, y), clipped to the frame."""
    sprite, alpha = text_sprite(text, size, colour)
    h, w = sprite.shape[:2]
    x = x - w if right else x
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    piece = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    area = frame[y0:y1, x0:x1]
    area[:] = (sprite[piece] * alpha[piece] + area * (1.0 - alpha[piece])).astype(np.uint8)


def blur_area(frame: np.ndarray, box: np.ndarray, mask: np.ndarray | None = None) -> None:
    """Blur an object strongly enough to lose faces and number plates.

    With a mask, the blur follows its shape plus a generous margin, because box and mask can lag behind a fast car.
    """
    height, width = frame.shape[:2]
    pad = 0 if mask is None else int(0.08 * max(box[2] - box[0], box[3] - box[1])) + 4
    x0, y0 = max(0, int(box[0]) - pad), max(0, int(box[1]) - pad)
    x1, y1 = min(width, int(np.ceil(box[2])) + pad), min(height, int(np.ceil(box[3])) + pad)
    area = frame[y0:y1, x0:x1]
    if area.size == 0:
        return
    kernel = max(5, int(0.09 * max(area.shape[:2])) | 1)
    blurred = cv2.blur(cv2.blur(area, (kernel, kernel)), (kernel, kernel))
    if mask is None:
        area[:] = blurred
        return
    # A box filter over the mask grows it by `pad` pixels on every side
    shape = cv2.blur(mask[y0:y1, x0:x1].astype(np.float32), (2 * pad + 1, 2 * pad + 1), borderType=cv2.BORDER_REPLICATE) > 1e-4
    area[shape] = blurred[shape]


def paint_colour(frame: np.ndarray, mask: np.ndarray, box: np.ndarray) -> str | None:
    """Colour of the bodywork, from the pixels of the mask only: a box would mix in the road."""
    x0, y0, x1, y1 = (max(0, int(v)) for v in box)
    inside = mask[y0:y1, x0:x1]
    body = cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if body.sum() < 150 or (~inside).sum() < 50:
        return None
    # The road around the car is the grey reference: subtracting it removes the tint of the light
    lab = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    road = np.median(lab[~inside], axis=0)
    light, a, b = (lab[body] - road).T
    # Most of the body must have colour, not only the lights or the number plate
    if np.percentile(np.hypot(a, b), 60) > 4.5:
        angle = np.degrees(np.arctan2(np.median(b), np.median(a))) % 360
        return "red" if angle < 50 or angle > 330 else "yellow" if angle < 110 else "green" if angle < 215 else "blue"
    brightness = np.percentile(light, 70)  # the bodywork, not the windows
    return "white" if brightness > 60 else "grey" if brightness > 0 else "black"


def count_paints(tracks: dict[int, Track]) -> Counter:
    return Counter(t.paint for t in tracks.values() if t.counted_as in VEHICLES and t.paint)


def riders(boxes: np.ndarray, kinds: list[str]) -> list[bool]:
    """Which people are riding a bicycle or a motorbike, or sitting inside a vehicle? They are not pedestrians."""
    result = [False] * len(kinds)
    for i, kind in enumerate(kinds):
        if kind != "person":
            continue
        px0, py0, px1, py1 = boxes[i]
        person_area = max((px1 - px0) * (py1 - py0), 1e-6)
        for j, other in enumerate(kinds):
            if other == "person":
                continue
            x0, y0, x1, y1 = boxes[j]
            shared = max(0.0, min(px1, x1) - max(px0, x0)) * max(0.0, min(py1, y1) - max(py0, y0)) / person_area
            on_two_wheels = other in ("bicycle", "motorbike") and shared > 0.3
            inside = other not in ("bicycle", "motorbike") and shared > 0.9 and py1 < y1 - 0.1 * (y1 - y0)
            if on_two_wheels or inside:
                result[i] = True
                break
    return result


def draw_hud(frame: np.ndarray, counts: Counter, labels: dict[str, str], seconds: float,
             extra: tuple[str, int, tuple[int, int, int]] | None = None) -> None:
    """Counter in the top-left corner, inside the safe area of Reels and Shorts."""
    height, width = frame.shape[:2]
    unit = min(width, height) / 1080
    x, y = int(100 * unit), int((165 if height > width else 60) * unit)
    size, gap, pad = max(8, int(34 * unit)), int(62 * unit), int(28 * unit)
    rows = [key for key in labels if key != "bus" or counts[key]]  # buses only appear if there are any
    panel_w, panel_h = int(470 * unit), gap * (len(rows) + 1 + (extra is not None)) + pad
    panel = frame[y:y + panel_h, x:x + panel_w]
    panel[:] = cv2.addWeighted(panel, 0.25, np.full_like(panel, DARK), 0.75, 0)
    paste_text(frame, clock(seconds), x + pad, y + pad, size, WHITE)
    for row, key in enumerate(rows, start=1):
        paste_text(frame, labels[key], x + pad, y + pad + row * gap, size, BLUE)
        paste_text(frame, str(counts[key]), x + panel_w - pad, y + pad + row * gap, size, ORANGE, right=True)
    if extra:
        label, number, colour = extra
        bottom = y + pad + (len(rows) + 1) * gap
        paste_text(frame, label, x + pad, bottom, size, colour)
        paste_text(frame, str(number), x + panel_w - pad, bottom, size, colour, right=True)


def save_pick_frame(frame: np.ndarray, output: Path) -> None:
    """Save a frame with a labelled grid, to read the ends of the counting line."""
    height, width = frame.shape[:2]
    size = max(10, min(width, height) // 50)
    for tenth in range(1, 10):
        x, y = width * tenth // 10, height * tenth // 10
        cv2.line(frame, (x, 0), (x, height), BLUE, 1)
        cv2.line(frame, (0, y), (width, y), BLUE, 1)
        paste_text(frame, f".{tenth}", x + 4, 6, size, ORANGE)
        paste_text(frame, f".{tenth}", 6, y + 4, size, ORANGE)
    cv2.imwrite(str(output), frame)
    logger.info(f"Frame saved to out/{output.name}: read where the line starts and ends, and pass it with --line X1 Y1 X2 Y2")


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(exist_ok=True)

    logger.info("── 1. Video ──")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(source_fps / MAX_FPS))
    fps = source_fps / step
    capture.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    ok, frame = capture.read()
    if not ok:
        raise SystemExit(f"No frame at second {args.start:g}")
    scale = min(1.0, MAX_SIDE / max(frame.shape[:2]))
    width, height = (int(side * scale) // 2 * 2 for side in (frame.shape[1], frame.shape[0]))
    logger.info(f"{args.video.name}: {width}x{height}, {fps:.1f} fps")
    if args.pick:
        save_pick_frame(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA), OUT_DIR / f"{args.video.stem}_pick.jpg")
        return

    # Enlarging a small video makes the network mistake cars for lorries
    imgsz = min(args.imgsz, int(np.ceil(max(width, height) / 32)) * 32)

    logger.info("── 2. Neural network ──")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)
    logger.info(f"{Path(args.model).stem} on {torch.cuda.get_device_name(0) if device != 'cpu' else 'CPU'}")

    logger.info("── 3. Paint, follow and count ──")
    out_video = OUT_DIR / f"{args.video.stem}_{args.highlight or args.style}.mp4"
    writer = imageio_ffmpeg.write_frames(str(out_video), (width, height), pix_fmt_in="bgr24", fps=fps, codec="libx264", quality=None,
                                         macro_block_size=2, output_params=["-crf", "18", "-preset", "veryfast", "-movflags", "+faststart"])
    writer.send(None)

    x1, y1, x2, y2 = args.line
    ends = (x1 * width, y1 * height), (x2 * width, y2 * height)
    line = CountingLine(*ends, margin=0.01 * min(width, height))
    line_px = [tuple(int(v) for v in end) for end in ends]
    thick = max(2, min(width, height) // 270)
    fixed_blurs = [np.array((a * width, b * height, c * width, d * height)) for a, b, c, d in args.blur_box]

    tracks: dict[int, Track] = defaultdict(Track)
    counts, directions = Counter(), Counter()
    max_frames = None if args.duration is None else int(args.duration * fps)
    n_frames, flash, busiest, started = 0, 0, 0, time.perf_counter()

    while ok and (max_frames is None or n_frames < max_frames):
        seconds = n_frames / fps
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

        # Low-confidence detections go in too: ByteTrack uses them to keep an ID alive.
        # No half precision: GTX 16xx cards return NaN with it.
        result = model.track(frame, persist=True, tracker=str(TRACKER), classes=list(CLASSES), conf=0.1, agnostic_nms=True,
                             retina_masks=True, imgsz=imgsz, device=device, verbose=False)[0]
        ids, kinds, boxes, masks = [], [], np.empty((0, 4)), None
        if result.boxes.id is not None:
            ids = result.boxes.id.int().tolist()
            kinds = [CLASSES[c] for c in result.boxes.cls.int().tolist()]
            boxes, masks = result.boxes.xyxy.cpu().numpy(), result.masks.data.cpu().numpy().astype(bool)
            scores = result.boxes.conf.tolist()
            for track_id, kind, box, score, rider, mask in zip(ids, kinds, boxes, scores, riders(boxes, kinds), masks):
                track = tracks[track_id]
                track.frames += 1
                track.first = n_frames if track.first < 0 else track.first
                track.last, track.box = n_frames, tuple(round(float(v)) for v in box)
                track.rider_frames += rider
                track.votes[kind] += score
                paint = paint_colour(frame, mask, box) if kind in VEHICLES else None
                if paint:
                    track.paints[paint] += 1
                centre = (float(box[0] + box[2]) / 2, float(box[1] + box[3]) / 2)
                track.trail.append(tuple(int(v) for v in centre))
                side = line.update(track, centre)
                if side and track.counted_as is None and not track.is_rider:
                    track.counted_as = track.kind
                    counts[track.kind] += 1
                    directions[line.direction_name(side)] += 1
                    flash = int(fps * 0.3)
                    logger.info(f"{clock(args.start + seconds)}  ID {track_id:<4} {track.kind:<10} {line.direction_name(side):<14} total {counts.total()}")
        busiest = max(busiest, sum(kind in VEHICLES for kind in kinds))

        # Blur first, paint afterwards: nothing readable reaches the output
        if not args.no_blur:
            for box, mask in zip(boxes, masks if masks is not None else []):
                blur_area(frame, box, mask)
        for box in fixed_blurs:
            blur_area(frame, box)

        if args.highlight:
            original = frame
            frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            tinted = cv2.addWeighted(original, 0.5, np.full_like(original, PAINTS[args.highlight]), 0.5, 0)
            for track_id, kind, mask in zip(ids, kinds, masks if masks is not None else []):
                if kind in VEHICLES and tracks[track_id].paint == args.highlight:
                    frame[mask] = tinted[mask]
        elif args.style == "pixels":
            frame = np.zeros_like(frame)
        if args.style in ("masks", "pixels") and not args.highlight:
            layer = frame.copy()
            for track_id, mask in zip(ids, masks if masks is not None else []):
                layer[mask] = id_colour(track_id)
            frame = cv2.addWeighted(layer, 0.6, frame, 0.4, 0) if args.style == "masks" else layer
        for track_id, box in zip(ids, boxes) if args.style != "plain" and not args.highlight else []:
            track, colour = tracks[track_id], id_colour(track_id)
            left, top, right, bottom = (int(v) for v in box)
            if args.style == "boxes":
                cv2.rectangle(frame, (left, top), (right, bottom), colour, thick)
            if not track.is_rider:
                cv2.polylines(frame, [np.array(track.trail, np.int32)], False, colour, thick, cv2.LINE_AA)
                size = max(8, min(width, height) // 45)
                paste_text(frame, f"ID {track_id}", left, top - size - 2 * thick, size, colour)

        if not args.no_hud and args.style != "plain":
            cv2.line(frame, *line_px, WHITE if flash else ORANGE, thick * (3 if flash else 2), cv2.LINE_AA)
            extra = None
            if args.highlight:
                extra = PAINT_LABELS[args.lang][args.highlight], count_paints(tracks)[args.highlight], PAINTS[args.highlight]
            draw_hud(frame, counts, LABELS[args.lang], seconds, extra)
        flash = max(0, flash - 1)

        writer.send(np.ascontiguousarray(frame))
        n_frames += 1
        for _ in range(step - 1):
            capture.grab()
        ok, frame = capture.read()

    writer.close()
    capture.release()
    elapsed, minutes = time.perf_counter() - started, n_frames / fps / 60

    logger.info("── 4. Result ──")
    vehicles = sum(counts[key] for key in VEHICLES)
    sightings = sum(t.frames for t in tracks.values() if t.counted_as in VEHICLES)
    for key in CLASSES.values():
        logger.info(f"{LABELS['en'][key]:<11}{counts[key]:>5}")
    logger.info("")
    for paint, number in count_paints(tracks).most_common():
        logger.info(f"{PAINT_LABELS['en'][paint]:<11}{number:>5}")
    logger.info("")
    for name, number in directions.most_common():
        logger.info(f"{name:<14}{number:>5}")
    logger.info("")
    seen = [t for t in tracks.values() if t.kind in VEHICLES and t.frames >= fps and not t.is_rider]
    seen_paints = Counter(t.paint for t in seen if t.paint)
    logger.info(f"SEEN: {len(seen)} different vehicles on screen for at least one second")
    logger.info("       " + ", ".join(f"{PAINT_LABELS['en'][k].lower()} {v}" for k, v in seen_paints.most_common()))
    logger.info(f"VIDEO: {clock(minutes * 60)} ({n_frames} frames), processed at {n_frames / elapsed:.1f} frames per second")
    logger.info(f"AT ONCE: {busiest} vehicles in a single frame at most")
    logger.info(f"WITHOUT IDs: those {vehicles} vehicles were detected {sightings:,} times")
    logger.success(f"CARS: {counts['car']}, that is {counts['car'] / minutes:.1f} per minute")
    logger.success(f"VEHICLES: {vehicles}, that is {vehicles / minutes:.1f} per minute")
    if minutes < 1:
        logger.warning("Less than a minute of video: the rate per minute is an extrapolation")
    (OUT_DIR / f"{args.video.stem}_tracks.json").write_text(json.dumps({i: {"kind": t.kind, "paint": t.paint, "paints": dict(t.paints), "first": t.first, "last": t.last, "frames": t.frames, "box": t.box, "counted": t.counted_as} for i, t in tracks.items() if t.frames}, indent=1))
    logger.info(f"Video saved to out/{out_video.name}")


if __name__ == "__main__":
    main()
