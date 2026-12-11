import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from earth import TEXTURE_PATH, TEXTURE_URL, Earth, download, facing, orthonormalise, rot_x, rot_y
from hands import BLUE, ORANGE, Hand, HandTracker, draw_hand, hand_mask

OUT_DIR = Path(__file__).parent / "out"

PINCH_ON, PINCH_OFF = 0.35, 0.50  # pinch closes below 0.35 hand sizes and opens above 0.50 (no flicker in between)
SPIN_DECAY = 0.9  # seconds for the spin to fade after letting go
APPEAR_AFTER = 0.3  # the fist (or hand) must stay this long before the globe appears (not a hand passing by)
FOLLOW = 0.12  # how fast the globe slides towards the pinching hand while you turn it
ZOOM_GRACE = 0.2  # seconds a hand may drop out without ending the zoom
IDLE_SPIN = np.radians(8)  # degrees per second when nobody touches it

logger.remove()
logger.add(sys.stdout, format="<level>{message}</level>", colorize=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spin and zoom a 3D Earth with your hands.")
    parser.add_argument("video", type=Path, nargs="?", help="Video file. Leave it out to use the webcam.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (when no video is given).")
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=None,
                        help="Flip the image like a mirror (default: yes for the webcam, no for videos).")
    parser.add_argument("--radius", type=float, default=0.22, help="Starting radius, as a fraction of the short side.")
    parser.add_argument("--centre", type=float, nargs=2, default=(0.5, 0.42), metavar=("X", "Y"),
                        help="Starting position of the globe, as fractions of width and height.")
    parser.add_argument("--start", type=float, nargs=2, default=(40.0, -4.0), metavar=("LAT", "LON"),
                        help="Place facing the camera at the start (default: Spain).")
    parser.add_argument("--sensitivity", type=float, default=1.0, help="Multiplies how much the globe turns.")
    parser.add_argument("--no-follow", action="store_true", help="Keep the globe where it is (do not bring it to your hands).")
    parser.add_argument("--no-occlusion", action="store_true", help="Draw the globe over the fingers too.")
    parser.add_argument("--appear-on", choices=["fist", "hand"], default="fist",
                        help="fist: the globe appears when you close a fist. hand: as soon as a hand stays in the picture.")
    parser.add_argument("--always-visible", action="store_true", help="Show the globe before any hand appears.")
    parser.add_argument("--numbers", action="store_true", help="Write the number of each of the 21 points.")
    parser.add_argument("--texture-width", type=int, default=2048, help="Texture width used to draw (detail vs speed).")
    parser.add_argument("--range", type=float, nargs=2, metavar=("START", "END"), help="Video: only these seconds.")
    parser.add_argument("--record", action="store_true", help="Webcam: also save the session to out/.")
    return parser.parse_args()


class OneEuroFilter:
    """
    Smooths a jittery point: strong smoothing when the hand is still (no shaking),
    little when it moves fast (no lag). Casiez et al., CHI 2012.
    """

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.01, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x: np.ndarray | None = None
        self.dx = np.zeros(2)

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, dt: float) -> np.ndarray:
        if self.x is None:
            self.x = x.astype(float)
            return self.x
        dx = (x - self.x) / dt
        self.dx = self.dx + self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
        self.x = self.x + self._alpha(cutoff, dt) * (x - self.x)
        return self.x

    def reset(self) -> None:
        self.x, self.dx = None, np.zeros(2)


class GlobeController:
    """Turns the 21 points of each hand into a rotation, a size and a position for the globe."""

    def __init__(self, width: int, height: int, args: argparse.Namespace) -> None:
        self.short_side = min(width, height)
        self.size = np.array([width, height], dtype=float)
        self.args = args
        self.home = (facing(*args.start), np.array(args.centre) * (width, height), args.radius * self.short_side)
        self.reset()

    def reset(self) -> None:
        self.rotation, self.centre, self.radius = self.home[0].copy(), self.home[1].copy(), self.home[2]
        self.spin = np.zeros(2)  # (yaw, pitch) in rad/s, kept after letting go
        self.pinched: dict[str, bool] = {}
        self.grab_filter, self.zoom_filters = OneEuroFilter(), [OneEuroFilter(), OneEuroFilter()]
        self.prev_grab: np.ndarray | None = None
        self.zoom_start: tuple[float, float] | None = None
        self.turned = np.zeros(2)  # degrees turned during the current grab, for the log
        self.dragged = 0.0
        self.mode = "idle"
        self.zoom_lost = 0.0
        self.seen = 0.0  # seconds the hand has been in the picture without a break
        self.appear = 1.0 if self.args.always_visible else 0.0

    def _update_pinch(self, hands: list[Hand]) -> list[bool]:
        states, keys = [], []
        for i, hand in enumerate(hands):
            key = hand.side if hand.side not in keys else f"{hand.side}{i}"
            keys.append(key)
            was = self.pinched.get(key, False)
            now = (hand.pinch < PINCH_ON if not was else hand.pinch < PINCH_OFF) and not hand.fist  # a fist is not a pinch
            states.append(now)
        self.pinched = dict(zip(keys, states))
        return states

    def update(self, hands: list[Hand], dt: float) -> list[bool]:
        pinched = self._update_pinch(hands)
        # The globe is born on a closed fist held for a moment (or on any hand that stays, with --appear-on hand)
        trigger = [h for h in hands if h.fist] if self.args.appear_on == "fist" else hands
        self.seen = self.seen + dt if trigger else 0.0
        if self.appear == 0.0 and self.seen >= APPEAR_AFTER:
            palm = trigger[0].palm_centre
            self.centre = palm.astype(float)
            what = "fist" if self.args.appear_on == "fist" else "palm"
            logger.info(f"Globe appears on the {trigger[0].side.lower()} {what} at ({palm[0]:.0f}, {palm[1]:.0f})")
        if self.appear > 0.0 or self.seen >= APPEAR_AFTER:
            self.appear = min(1.0, self.appear + dt / 0.5)
        if self.appear == 0.0:
            return pinched  # nothing to hold yet
        grabbing = [h for h, p in zip(hands, pinched) if p]

        if len(grabbing) >= 2:
            self.zoom_lost = 0.0
            self._zoom(grabbing[:2], dt)
        elif self.mode == "zoom" and self.zoom_lost < ZOOM_GRACE:
            self.zoom_lost += dt  # a hand flickered for a moment: keep zooming instead of jumping to rotate
        else:
            if self.mode == "zoom":
                self._end_zoom()
            if len(grabbing) == 1:
                self._rotate(grabbing[0], dt)
            else:
                if self.mode == "rotate":
                    self._end_rotate()
                self._coast(dt)
        self.rotation = orthonormalise(self.rotation)
        # Keep the whole globe inside the picture
        margin = min(self.radius, self.size.min() / 2)
        self.centre = np.clip(self.centre, margin, self.size - margin)
        return pinched

    def _rotate(self, hand: Hand, dt: float) -> None:
        grab = self.grab_filter(hand.grab_point, dt)
        if self.mode != "rotate":
            self.mode, self.prev_grab, self.turned, self.dragged = "rotate", grab.copy(), np.zeros(2), 0.0
            logger.info(f"GRAB   pinch {hand.pinch:.2f} hand sizes ({hand.side} hand)")
            return
        delta = grab - self.prev_grab
        self.prev_grab = grab.copy()
        if np.linalg.norm(delta) > self.radius:  # the other hand took over: do not jump
            return
        # Like dragging the surface with a finger: moving one radius turns it one radian (arc = radius x angle)
        yaw, pitch = delta / self.radius * self.args.sensitivity
        self.turn(yaw, pitch)
        if not self.args.no_follow:
            self.centre += FOLLOW * (grab - self.centre)  # the globe comes to the hand that holds it
        self.spin = 0.7 * self.spin + 0.3 * np.array([yaw, pitch]) / dt
        self.turned += np.degrees([yaw, pitch])
        self.dragged += float(np.linalg.norm(delta))

    def _end_rotate(self) -> None:
        logger.info(f"LET GO dragged {self.dragged:.0f} px with radius {self.radius:.0f} px "
                    f"-> yaw {self.turned[0]:+.0f} deg, pitch {self.turned[1]:+.0f} deg")
        self.grab_filter.reset()
        self.mode = "coast"

    def _zoom(self, hands: list[Hand], dt: float) -> None:
        if self.mode == "rotate":
            self._end_rotate()
        a = self.zoom_filters[0](hands[0].grab_point, dt)
        b = self.zoom_filters[1](hands[1].grab_point, dt)
        distance = float(np.linalg.norm(a - b))
        self.zoom_distance = distance
        if self.mode != "zoom":
            self.mode, self.zoom_start, self.spin = "zoom", (distance, self.radius), np.zeros(2)
            logger.info(f"ZOOM   two pinches, {distance:.0f} px apart")
            return
        # Pinch-to-zoom: the globe grows by the same factor as the gap between the hands, and sits between them
        start_distance, start_radius = self.zoom_start
        target = start_radius * distance / max(start_distance, 1.0)
        target = float(np.clip(target, 0.08 * self.short_side, 0.75 * self.short_side))
        self.radius += 0.5 * (target - self.radius)
        if not self.args.no_follow:
            self.centre += 0.35 * ((a + b) / 2 - self.centre)

    def _end_zoom(self) -> None:
        logger.info(f"ZOOM   hands {self.zoom_distance:.0f} px apart -> radius {self.radius:.0f} px "
                    f"(x{self.radius / self.zoom_start[1]:.2f})")
        for f in self.zoom_filters:
            f.reset()
        self.mode = "coast"

    def _coast(self, dt: float) -> None:
        self.spin *= np.exp(-dt / SPIN_DECAY)
        if np.linalg.norm(self.spin) > IDLE_SPIN:
            self.turn(*(self.spin * dt))
        else:
            self.mode = "idle"
            self.turn(IDLE_SPIN * dt, 0.0)

    def turn(self, yaw: float, pitch: float) -> None:
        """Left-right spins the Earth about its own axis (north stays up); up-down tilts it towards you."""
        self.rotation = rot_x(pitch) @ self.rotation @ rot_y(yaw)


def draw_hud(frame: np.ndarray, hands: list[Hand], pinched: list[bool], ctrl: GlobeController) -> None:
    """Numbers on screen for the debug video: pinch of each hand and what the globe is doing."""
    scale = max(1.0, frame.shape[0] / 720) * 0.6
    lines = [(f"hands: {len(hands)}", BLUE)]
    for hand, p in zip(hands, pinched):
        state = "  GRAB" if p else ("  FIST" if hand.fist else "")
        lines.append((f"{hand.side.lower()}: pinch {hand.pinch:.2f}{state}", ORANGE if state else BLUE))
    if ctrl.mode == "rotate":
        lines.append((f"yaw {ctrl.turned[0]:+.0f}  pitch {ctrl.turned[1]:+.0f} deg", ORANGE))
    elif ctrl.mode == "zoom":
        lines.append((f"zoom x{ctrl.radius / ctrl.zoom_start[1]:.2f}", ORANGE))
    step, margin = int(36 * scale / 0.6), int(20 * scale / 0.6)
    width = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] for t, _ in lines)
    box = frame[margin // 2:margin // 2 + step * len(lines) + margin, margin // 2:margin * 2 + width]
    box[:] = (box * 0.35 + np.array([21, 16, 14]) * 0.65).astype(np.uint8)  # dark panel (#0E1015) behind the text
    y = margin // 2 + step
    for text, colour in lines:
        cv2.putText(frame, text, (margin, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, max(1, int(2 * scale)), cv2.LINE_AA)
        y += step


def compose(frame: np.ndarray, hands: list[Hand], pinched: list[bool], ctrl: GlobeController, earth: Earth,
            args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    """Two pictures per frame: the clean effect, and the same with the 21 points and the numbers."""
    clean = frame.copy()
    if ctrl.appear > 0:
        ease = 1 - (1 - ctrl.appear) ** 3
        earth.draw(clean, ctrl.rotation, ctrl.centre, ctrl.radius * ease, opacity=min(1.0, ctrl.appear * 2))
    if hands and not args.no_occlusion:
        # Put the fingers back in front of the globe, so it looks held and not pasted on top
        mask = hand_mask(frame.shape, hands)
        clean = cv2.blendLinear(frame, clean, mask, 1.0 - mask)
    debug = clean.copy()
    for hand, p in zip(hands, pinched):
        draw_hand(debug, hand, p, args.numbers)
    draw_hud(debug, hands, pinched, ctrl)
    return clean, debug


def open_writers(stem: str, fps: float, size: tuple[int, int]) -> list[cv2.VideoWriter]:
    OUT_DIR.mkdir(exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    paths = [OUT_DIR / f"{stem}_globe.mp4", OUT_DIR / f"{stem}_hands.mp4"]
    for path in paths:
        logger.info(f"Writing out/{path.name}")
    return [cv2.VideoWriter(str(p), fourcc, fps, size) for p in paths]


def main() -> None:
    args = parse_args()
    live = args.video is None
    mirror = live if args.mirror is None else args.mirror

    logger.info("-- 1. The Earth --")
    earth = Earth(download(TEXTURE_URL, TEXTURE_PATH), args.texture_width)

    logger.info("-- 2. The hand network --")
    tracker = HandTracker()
    logger.info("Palm detector + 21-point landmark model loaded (runs on the CPU)")

    capture = cv2.VideoCapture(args.camera if live else str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {'camera ' + str(args.camera) if live else args.video}")
    if live:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    fps = fps if 1 < fps < 121 else 30.0
    first, last = (0, None)
    if args.range and not live:
        first, last = int(args.range[0] * fps), int(args.range[1] * fps)
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    ok, frame = capture.read()
    if not ok:
        raise SystemExit("Could not read the first frame")
    height, width = frame.shape[:2]
    total = (last or int(capture.get(cv2.CAP_PROP_FRAME_COUNT))) - first if not live else 0
    logger.info(f"-- 3. {'Webcam' if live else args.video.name}: {width}x{height}, {fps:.0f} fps"
                + (f", {total} frames" if total else "") + " --")
    if live:
        logger.info("Pinch with one hand and drag to spin it. Pinch with both hands and pull apart to zoom.")
        logger.info("Keys: q quit, h hide/show the hand, r reset")

    ctrl = GlobeController(width, height, args)
    writers = open_writers(args.video.stem if not live else time.strftime("webcam_%Y%m%d_%H%M%S"), fps,
                           (width, height)) if (not live or args.record) else []
    show_hands, index, start, last_log = True, 0, time.monotonic(), time.monotonic()
    previous = start
    while ok and (not total or index < total):
        if mirror:
            frame = cv2.flip(frame, 1)
        if live:
            now = time.monotonic()
            dt, timestamp = max(now - previous, 1e-3), int((now - start) * 1000)
            previous = now
        else:
            dt, timestamp = 1.0 / fps, int(index * 1000 / fps)

        hands = tracker(frame, timestamp)
        pinched = ctrl.update(hands, dt)
        clean, debug = compose(frame, hands, pinched, ctrl, earth, args)
        for writer, image in zip(writers, (clean, debug)):
            writer.write(image)

        if live:
            cv2.imshow("hand globe", debug if show_hands else clean)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("h"):
                show_hands = not show_hands
            if key == ord("r"):
                ctrl.reset()
        elif time.monotonic() - last_log > 2:
            last_log = time.monotonic()
            logger.info(f"frame {index}/{total}  ({index / (last_log - start):.1f} fps)")
        index += 1
        ok, frame = capture.read()

    elapsed = time.monotonic() - start
    logger.info(f"Done: {index} frames in {elapsed:.1f} s ({index / elapsed:.1f} fps)")
    capture.release()
    tracker.close()
    for writer in writers:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
