from collections.abc import Callable
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 30
FONTS = Path(__file__).resolve().parent / "fonts"
DARK = (14, 16, 21)
PANEL = (27, 31, 41)
GRID = (44, 50, 64)
MUTED = (150, 162, 180)
WHITE = (240, 246, 250)
LINE_COLOURS = [(200, 243, 255), (61, 220, 132), (255, 92, 35)]  # one per learning rate, always the same

TEXT = {
    "en": {"target": "the photo they have to paint", "step": "step", "loss": "error", "boom": "infinity"},
    "es": {"target": "la foto que tienen que pintar", "step": "paso", "loss": "error", "boom": "infinito"},
}


def retro(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / "PressStart2P-Regular.ttf"), size)


def plain(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / "Poppins-SemiBold.ttf"), size)


def fit(text: str, maker: Callable, size: int, width: float) -> ImageFont.FreeTypeFont:
    """Largest font up to `size` that keeps the text within `width`."""
    while size > 10 and maker(size).getlength(text) > width:
        size -= 1
    return maker(size)


def number(value: float, lang: str, decimals: int = 0) -> str:
    """Format a number, with Spanish separators if needed."""
    text = f"{value:,.{decimals}f}"
    return text.translate(str.maketrans(",.", ".,")) if lang == "es" else text


def rate(value: float, lang: str) -> str:
    text = np.format_float_positional(value, trim="-")
    return text.replace(".", ",") if lang == "es" else text


def loss_text(value: float, lang: str) -> str:
    return number(value, lang, 3 if value < 100 else 0)


class Run:
    """One training run, ready to be drawn at any step."""

    def __init__(self, data: dict, colour: tuple, side: int) -> None:
        self.lr, self.colour, self.side = data["lr"], colour, side
        self.losses, self.drawings = data["losses"], data["drawings"]
        self.exploded = data["exploded"]
        self.last = len(self.losses) - 1
        rng = np.random.default_rng(0)
        self.kick = rng.normal(0, 1, (side * side, 2))  # random push for each pixel when the run blows up

    def dead(self, step: int) -> bool:
        return self.exploded and step >= self.last

    def panel(self, step: int, size: int, since_death: float, lang: str) -> Image.Image:
        """The painting at this step, exactly as the network produced it.

        If the run has blown up, the pixels of its last painting fly apart. That part is only a visual effect.
        """
        colours = self.drawings[min(step, len(self.drawings) - 1)]
        if not self.dead(step):
            return Image.fromarray(colours.reshape(self.side, self.side, 3)).resize((size, size), Image.BICUBIC)
        img = Image.new("RGB", (size, size), PANEL)
        d = ImageDraw.Draw(img)
        cell = size / self.side
        if since_death < 1.0:
            rows, cols = np.divmod(np.arange(self.side**2), self.side)
            home = np.stack([cols, rows], axis=1) + 0.5
            away = (home - self.side / 2) * 2.2 + self.kick * self.side / 3
            where = (home + away * (1 - (1 - since_death) ** 2)) * cell
            half = cell / 2 * (1 - 0.6 * since_death)
            for (x, y), c in zip(where, colours):
                d.rectangle([x - half, y - half, x + half, y + half], fill=tuple(int(v) for v in c))
        if since_death > 0.35:
            label = TEXT[lang]["boom"]
            d.text((size / 2, size / 2), label, font=fit(label, retro, 60, size * 0.86), fill=self.colour, anchor="mm",
                   stroke_width=max(3, size // 60), stroke_fill=DARK)
        return img

    def score(self, step: int, lang: str) -> str:
        return TEXT[lang]["boom"] if self.dead(step) else loss_text(self.losses[step], lang)


def clock(t: float, duration: float, steps: int) -> int:
    """Steps speed up with time, so the first ones can be seen one by one."""
    u = min(1.0, max(0.0, t / duration))
    return min(steps, int((steps + 1) ** u - 1 + 1e-6))


def death_time(run: Run, duration: float, steps: int) -> float:
    """Second at which the run blows up on screen."""
    if not run.exploded:
        return float("inf")
    return duration * np.log(run.last + 1) / np.log(steps + 1)


def draw_chart(d: ImageDraw.ImageDraw, box: tuple, runs: list[Run], t: float, duration: float, steps: int,
               lang: str) -> None:
    """Loss curves drawn live. Steps go on a logarithmic axis, so the pen moves at a constant speed."""
    x0, y0, x1, y1 = box
    span = np.log(steps + 1)
    chart_top = 1.7 * runs[0].losses[0]  # anything above this error leaves the chart
    xs = lambda s: x0 + (x1 - x0) * np.log(np.asarray(s) + 1) / span  # noqa: E731
    ys = lambda v: y1 - (y1 - y0) * np.asarray(v) / chart_top  # noqa: E731
    small = plain(28)
    for value in np.arange(0, 0.85 * chart_top, 0.1):
        d.line([x0, ys(value), x1, ys(value)], fill=GRID, width=2)
        d.text((x0 - 16, ys(value)), number(value, lang, 1), font=small, fill=MUTED, anchor="rm")
    d.text((x0 - 16, y0 + 10), TEXT[lang]["loss"], font=small, fill=WHITE, anchor="rm")
    ticks = [s for s in (1, 10, 100, 1000, 10_000) if s <= steps]
    for s in ticks:
        d.text((xs(s), y1 + 12), number(s, lang), font=small, fill=MUTED, anchor="mt")
    d.text(((x0 + x1) / 2, y1 + 50), TEXT[lang]["step"], font=small, fill=WHITE, anchor="mt")

    pen = min(1.0, t / duration) * span  # how far the pen has gone, in log steps
    for run in runs:
        seen = [s for s in range(run.last + 1) if np.log(s + 1) <= pen]
        # Thin out the points: one per horizontal pixel is enough
        points, previous = [], -1e9
        for s in seen:
            x = float(xs(s))
            if x - previous < 1.5 and s != seen[-1]:
                continue
            previous = x
            loss = run.losses[s]
            if not np.isfinite(loss) or loss > chart_top:
                (xa, ya), top = points[-1], float(y0)
                frac = (chart_top - run.losses[s - 1]) / (loss - run.losses[s - 1]) if np.isfinite(loss) else 1
                xt = xa + (x - xa) * max(0.35, frac)  # lean the arrow a little so that it can be seen
                d.line([xa, ya, xt, top], fill=run.colour, width=7)
                d.polygon([(xt - 16, top + 6), (xt + 16, top + 6), (xt + 3, top - 26)], fill=run.colour)
                if run.exploded and np.log(run.last + 1) <= pen:
                    d.text((xt + 32, top), TEXT[lang]["boom"], font=retro(30), fill=run.colour, anchor="lm")
                points = []
                break
            points.append((x, float(ys(loss))))
        if len(points) > 1:
            d.line(points, fill=run.colour, width=7, joint="curve")
        if points:
            x, y = points[-1]
            d.ellipse([x - 10, y - 10, x + 10, y + 10], fill=run.colour, outline=DARK, width=3)


def draw_trio(img: Image.Image, runs: list[Run], t: float, duration: float, steps: int, lang: str,
              left: int, top: int, size: int, gap: int) -> None:
    """Three drawings side by side: learning rate above, score below."""
    d = ImageDraw.Draw(img)
    step = clock(t, duration, steps)
    for i, run in enumerate(runs):
        x = left + i * (size + gap)
        title = rate(run.lr, lang)
        d.text((x + size / 2, top + 22), title, font=fit(title, retro, 34, size - 10), fill=run.colour, anchor="mm")
        since = t - death_time(run, duration, steps)
        img.paste(run.panel(step, size, since, lang), (x, top + 54))
        score = run.score(step, lang)
        font = fit(score, retro, 34, size)
        d.text((x + size / 2, top + 54 + size + 34), score, font=font, fill=run.colour, anchor="mm")


def full_frame(runs: list[Run], target: Image.Image, t: float, duration: float, steps: int, lang: str) -> Image.Image:
    """1080 x 1920, with everything above y = 1260 to leave room for the subtitles."""
    img = Image.new("RGB", (1080, 1920), DARK)
    d = ImageDraw.Draw(img)
    img.paste(target.resize((196, 196), Image.BICUBIC), (100, 165))
    d.text((330, 200), TEXT[lang]["target"], font=plain(38), fill=WHITE, anchor="lm")
    count = f"{TEXT[lang]['step']} {number(clock(t, duration, steps), lang)}"
    d.text((330, 265), count, font=retro(34), fill=WHITE, anchor="lm")
    d.text((330, 338), "learning rate:", font=plain(38), fill=MUTED, anchor="lm")
    draw_trio(img, runs, t, duration, steps, lang, left=100, top=400, size=280, gap=20)
    draw_chart(d, (190, 895, 980, 1160), runs, t, duration, steps, lang)
    return img


def card_frame(runs: list[Run], t: float, duration: float, steps: int, lang: str) -> Image.Image:
    """880 x 400 card for the box above the face."""
    img = Image.new("RGB", (880, 400), DARK)
    draw_trio(img, runs, t, duration, steps, lang, left=25, top=8, size=262, gap=22)
    return img


def single_frame(run: Run, t: float, duration: float, steps: int, lang: str, step: int, since: float) -> Image.Image:
    """880 x 400 card with one run: the drawing on the left, its numbers on the right."""
    img = Image.new("RGB", (880, 400), DARK)
    d = ImageDraw.Draw(img)
    img.paste(run.panel(step, 360, since, lang), (20, 20))
    x, width = 410, 450
    d.text((x, 40), "learning rate", font=plain(32), fill=MUTED, anchor="lm")
    title = rate(run.lr, lang)
    d.text((x, 98), title, font=fit(title, retro, 60, width), fill=run.colour, anchor="lm")
    d.text((x, 182), f"{TEXT[lang]['step']} {number(step, lang)}", font=retro(28), fill=WHITE, anchor="lm")
    d.text((x, 256), TEXT[lang]["loss"], font=plain(32), fill=MUTED, anchor="lm")
    value = run.score(step, lang)
    d.text((x, 320), value, font=fit(value, retro, 64, width), fill=run.colour, anchor="lm")
    return img


def write_video(path: Path, size: tuple[int, int], duration: float, draw: Callable[[float], Image.Image]) -> Path:
    """Encode the frames as H.264 and save the last one as a PNG next to the video."""
    writer = imageio_ffmpeg.write_frames(str(path), size, fps=FPS, codec="libx264", pix_fmt_out="yuv420p",
                                         macro_block_size=2, output_params=["-crf", "14", "-preset", "medium"])
    writer.send(None)
    frame = None
    for i in range(round(duration * FPS)):
        frame = draw(i / FPS)
        writer.send(frame.tobytes())
    writer.close()
    frame.save(path.with_suffix(".png"))
    return path


def render_all(data: list[dict], photo: np.ndarray, steps: int, lang: str, out_dir: Path) -> list[Path]:
    """Render the full-screen race, the card and one clip per learning rate."""
    runs = [Run(r, LINE_COLOURS[i % len(LINE_COLOURS)], photo.shape[0]) for i, r in enumerate(data)]
    target = Image.fromarray(photo)
    paths = []
    if len(runs) == 3:  # these two layouts are designed for three runs
        race, hold = 9.0, 2.0
        paths.append(write_video(out_dir / "race_full.mp4", (1080, 1920), race + hold,
                                 lambda t: full_frame(runs, target, t, race, steps, lang)))
        paths.append(write_video(out_dir / "race_card.mp4", (880, 400), race + hold,
                                 lambda t: card_frame(runs, t, race, steps, lang)))
    for run in runs:
        if run.exploded:
            pace = 1.2  # seconds per step, to watch the error grow
            length = run.last * pace
            draw = lambda t, r=run, p=pace, n=length: single_frame(  # noqa: E731
                r, t, n, steps, lang, min(r.last, int(t / p + 1e-6)), t - n)
        else:
            length = 5.0
            draw = lambda t, r=run, n=length: single_frame(r, t, n, steps, lang, clock(t, n, steps), 0)  # noqa: E731
        name = np.format_float_positional(run.lr, trim="-").replace(".", "_")
        paths.append(write_video(out_dir / f"single_lr_{name}.mp4", (880, 400), length + 2.0, draw))
    return paths
