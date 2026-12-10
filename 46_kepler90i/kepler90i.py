import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
RUNS_DIR = HERE / "runs"

BKJD_OFFSET = 2454833.0  # Kepler time = BJD - 2454833

# Kepler-90i as published by Shallue & Vanderburg (2018), via TEPCat
I_PERIOD = 14.44912  # days
I_T0_BJD = 2455644.3488  # mid-transit, BJD
I_DURATION_H = 2.81  # hours

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

# Brand palette (the figures go straight into the video)
BG = "#0E1015"
ORANGE = "#FF5C23"
BLUE = "#C8F3FF"
GREY = "#5A6470"

TEXT = {
    "es": {
        "time": "Días (calendario de Kepler)",
        "brightness": "Brillo (ppm)",
        "hours": "Horas desde el centro del tránsito",
        "period": "Periodo (días)",
        "power": "Potencia BLS",
    },
    "en": {
        "time": "Days (Kepler time)",
        "brightness": "Brightness (ppm)",
        "hours": "Hours from mid-transit",
        "period": "Period (days)",
        "power": "BLS power",
    },
}


def setup_logging(log_file: Path | None = None) -> None:
    logger.remove()
    logger.add(sys.stderr, format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>", colorize=True)
    if log_file is not None:
        logger.add(log_file, format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}", colorize=False)


# ---------------------------------------------------------------- data


ARCHIVE_URLS = [
    "https://archive.stsci.edu/missions/kepler/lightcurves/0114/011442793/",
    "https://archive.stsci.edu/pub/kepler/lightcurves/0114/011442793/",
]


def _get(url: str, retries: int = 3) -> bytes:
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except Exception as error:
            if attempt == retries:
                raise
            logger.warning(f"{error} · retrying ({attempt}/{retries - 1})")
            time.sleep(5 * attempt)
    raise RuntimeError("unreachable")


def download_fits(fits_dir: Path, archive_urls: list[str]) -> list[Path]:
    """Fetch the long-cadence light-curve files straight from the public Kepler folder at MAST."""
    fits_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(fits_dir.glob("*_llc.fits"))
    if existing:
        return existing
    for base in archive_urls:
        try:
            logger.info(f"Listing the Kepler-90 files at {base}")
            listing = _get(base).decode("utf-8", errors="ignore")
            break
        except Exception as error:
            logger.warning(f"Could not list {base}: {error}")
    else:
        raise RuntimeError("MAST is not answering; download the *_llc.fits files by hand (see README)")
    names = sorted(set(re.findall(r'href="(kplr011442793-\d+_llc\.fits)"', listing)))
    logger.info(f"Downloading {len(names)} files (one per quarter)…")
    for k, name in enumerate(names, 1):
        (fits_dir / name).write_bytes(_get(base + name))
        logger.info(f"  {k}/{len(names)} {name}")
    return sorted(fits_dir.glob("*_llc.fits"))


def download_light_curve(data_dir: Path, archive_urls: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
    """Every long-cadence Kepler quarter of Kepler-90, stitched and normalised to 1."""
    from astropy.io import fits

    cache = data_dir / "kepler90_long_cadence.npz"
    if cache.exists():
        logger.info(f"Loading the light curve from the cache {cache.name}")
        arrays = np.load(cache)
        return arrays["time"], arrays["flux"], int(arrays["quarters"])

    files = download_fits(data_dir / "fits", archive_urls)
    if not files:
        raise FileNotFoundError(f"No *_llc.fits files in {data_dir / 'fits'}")
    times, fluxes = [], []
    for path in files:
        with fits.open(path) as hdul:
            table = hdul[1].data
            t = np.asarray(table["TIME"], dtype=float)
            f = np.asarray(table["PDCSAP_FLUX"], dtype=float)
            good = np.isfinite(t) & np.isfinite(f) & (np.asarray(table["SAP_QUALITY"]) == 0)
        if good.sum() < 100:
            continue
        # Each quarter has its own zero point: divide by its median so they all sit at 1
        times.append(t[good])
        fluxes.append(f[good] / np.median(f[good]))
    order = np.argsort(np.concatenate(times))
    time_bkjd = np.concatenate(times)[order]
    flux = np.concatenate(fluxes)[order]
    np.savez(cache, time=time_bkjd, flux=flux, quarters=len(times))
    return time_bkjd, flux, len(times)


def fetch_ephemerides() -> list[dict]:
    """Period, mid-transit and duration of the known Kepler-90 planets (NASA Exoplanet Archive)."""
    # The archive files the star under both names (Kepler-90 and its catalogue name KOI-351)
    query = (
        "select pl_name,hostname,pl_orbper,pl_tranmid,pl_trandur from pscomppars "
        "where hostname in ('Kepler-90','KOI-351') or pl_name like 'Kepler-90 %' or pl_name like 'KOI-351 %' "
        "order by pl_orbper"
    )
    url = f"{TAP_URL}?{urllib.parse.urlencode({'query': query, 'format': 'json'})}"
    with urllib.request.urlopen(url, timeout=60) as response:
        rows = json.load(response)
    logger.info(f"The archive returned {len(rows)} planets: " + ", ".join(r["pl_name"] for r in rows))
    planets = []
    for row in rows:
        if None in (row["pl_orbper"], row["pl_tranmid"], row["pl_trandur"]):
            logger.warning(f"{row['pl_name']} has no transit ephemeris in the archive: it stays in")
            continue
        planets.append(
            {
                "name": row["pl_name"],
                "period": float(row["pl_orbper"]),
                "t0": float(row["pl_tranmid"]) - BKJD_OFFSET,
                "duration": float(row["pl_trandur"]) / 24,
            }
        )
    return planets


def phase_days(time_bkjd: np.ndarray, period: float, t0: float) -> np.ndarray:
    """Time from the nearest transit centre, in days (between -P/2 and +P/2)."""
    return (time_bkjd - t0 + 0.5 * period) % period - 0.5 * period


def transit_mask(time_bkjd: np.ndarray, planets: list[dict]) -> np.ndarray:
    """True where any of the given planets is (or might be) in front of the star."""
    mask = np.zeros_like(time_bkjd, dtype=bool)
    for p in planets:
        # The two outer giants wobble by hours (transit-timing variations): give them room
        half_width = 1.5 * p["duration"] + (0.5 if p["period"] > 150 else 0.0)
        mask |= np.abs(phase_days(time_bkjd, p["period"], p["t0"])) < half_width
    return mask


def flatten(time_bkjd: np.ndarray, flux: np.ndarray, mask: np.ndarray, window_days: float) -> np.ndarray:
    """Remove the slow wiggles of the star and the telescope, ignoring the transits themselves."""
    import lightkurve as lk

    cadence = np.median(np.diff(time_bkjd))
    window = int(window_days / cadence) // 2 * 2 + 1
    lc = lk.LightCurve(time=time_bkjd, flux=flux)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flat = lc.flatten(window_length=window, mask=mask)
    return np.asarray(flat.flux.value, dtype=float)


def robust_std(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def dip_stats(time_bkjd: np.ndarray, flux: np.ndarray, period: float, t0: float, duration: float) -> dict:
    """How deep is the dip at this period, and how sure can we be it is not noise?"""
    ph = phase_days(time_bkjd, period, t0)
    inside = np.abs(ph) < 0.5 * duration
    outside = (np.abs(ph) > duration) & (np.abs(ph) < 4 * duration)
    depth = float(np.median(flux[outside]) - np.mean(flux[inside]))
    error = robust_std(flux[outside]) / np.sqrt(inside.sum())
    epochs = np.unique(np.round((time_bkjd[inside] - t0) / period))
    return {
        "depth_ppm": depth * 1e6,
        "sigma": depth / error,
        "points_in_transit": int(inside.sum()),
        "transits": int(len(epochs)),
    }


# ---------------------------------------------------------------- figures


def _axes(width: float, height: float):
    fig = plt.figure(figsize=(width, height), facecolor=BG, dpi=200)
    ax = fig.add_subplot(111, facecolor=BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.tick_params(colors=BLUE, labelsize=9)
    return fig, ax


def binned(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.digitize(x, edges) - 1
    centres, means = [], []
    for k in range(len(edges) - 1):
        sel = idx == k
        if sel.sum() >= 5:
            centres.append(0.5 * (edges[k] + edges[k + 1]))
            means.append(np.mean(y[sel]))
    return np.asarray(centres), np.asarray(means)


def plot_raw(time_bkjd: np.ndarray, flux: np.ndarray, out: Path, lang: str) -> None:
    fig, ax = _axes(8, 3.6)
    ax.plot(time_bkjd, (flux - 1) * 1e6, ".", ms=0.6, color=BLUE, alpha=0.5, rasterized=True)
    lo, hi = np.percentile((flux - 1) * 1e6, [0.5, 99.9])
    ax.set_ylim(lo - 200, hi + 200)
    ax.set_xlabel(TEXT[lang]["time"], color=BLUE)
    ax.set_ylabel(TEXT[lang]["brightness"], color=BLUE)
    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def plot_fold(time_bkjd: np.ndarray, flux: np.ndarray, period: float, t0: float, out: Path, lang: str, ylim: float) -> None:
    # One-hour bins over ±8 h: the transit lasts 2.8 h, so the U is three or four points wide
    hours = phase_days(time_bkjd, period, t0) * 24
    near = np.abs(hours) < 8
    ppm = (flux[near] - 1) * 1e6
    centres, means = binned(hours[near], ppm, np.arange(-8, 8.01, 1.0))
    fig, ax = _axes(6, 4.2)
    ax.plot(hours[near], ppm, ".", ms=1.2, color=GREY, alpha=0.35, rasterized=True)
    ax.plot(centres, means, "o-", ms=4, lw=1.5, color=ORANGE)
    ax.axhline(0, color=BLUE, lw=0.6, alpha=0.4)
    ax.set_ylim(-ylim, 0.6 * ylim)
    ax.set_xlim(-8, 8)
    ax.set_xlabel(TEXT[lang]["hours"], color=BLUE)
    ax.set_ylabel(TEXT[lang]["brightness"], color=BLUE)
    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def plot_periodogram(periods: np.ndarray, power: np.ndarray, out: Path, lang: str) -> None:
    fig, ax = _axes(8, 3.6)
    ax.plot(periods, power, lw=0.5, color=BLUE)
    # Paint the Kepler-90i peak in orange on top of the rest, with a marker above it
    near_i = np.abs(periods / I_PERIOD - 1) < 0.002
    ax.plot(periods[near_i], power[near_i], lw=1.2, color=ORANGE)
    top = power[near_i].max()
    ax.plot([periods[near_i][np.argmax(power[near_i])]], [top * 1.06], "v", ms=8, color=ORANGE)
    ax.set_ylim(top=top * 1.15)
    ax.set_xscale("log")
    ax.set_xlabel(TEXT[lang]["period"], color=BLUE)
    ax.set_ylabel(TEXT[lang]["power"], color=BLUE)
    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------- blind search


def is_alias(p: float, q: float, tolerance: float = 0.002) -> bool:
    ratio = p / q
    return any(abs(ratio - a / b) < tolerance * a / b for a in range(1, 8) for b in range(1, 8))


def blind_search(time_bkjd: np.ndarray, flux: np.ndarray, max_period: float) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Box Least Squares: slide a box-shaped dip over every period and keep the best fits."""
    from astropy.timeseries import BoxLeastSquares

    durations = np.array([1.5, 2.0, 2.8, 4.0, 6.0]) / 24
    baseline = time_bkjd.max() - time_bkjd.min()
    # Step so that the predicted transits drift less than a third of the shortest duration
    ratio = 1 + durations.min() / (3 * baseline)
    periods = np.exp(np.arange(np.log(1.0), np.log(max_period), np.log(ratio)))
    logger.info(f"Trying {len(periods):,} periods between 1 and {max_period:.0f} days…")
    bls = BoxLeastSquares(time_bkjd, flux, dy=np.full_like(flux, robust_std(flux)))
    result = bls.power(periods, durations, objective="snr")
    power = np.asarray(result.power)

    peaks = []
    for k in np.argsort(power)[::-1]:
        p = periods[k]
        # Skip echoes of peaks already kept: the same period, or simple ratios such as 2/3 or 5/2
        if any(is_alias(p, pk["period"]) for pk in peaks):
            continue
        peaks.append({"period": float(p), "snr": float(power[k]), "duration_h": float(result.duration[k] * 24)})
        if len(peaks) == 5:
            break
    return periods, power, peaks


# ---------------------------------------------------------------- main


def run(args: argparse.Namespace) -> None:
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(args.runs_dir / "kepler90i.log")
    start = time.perf_counter()

    time_bkjd, flux, quarters = download_light_curve(args.data_dir, [args.archive_url] if args.archive_url else ARCHIVE_URLS)
    days = time_bkjd.max() - time_bkjd.min()
    logger.info(f"Kepler-90: {len(time_bkjd):,} brightness measurements over {days:,.0f} days ({quarters} quarters)")
    plot_raw(time_bkjd, flux, args.runs_dir / "raw_light_curve.png", args.lang)

    t0_i = I_T0_BJD - BKJD_OFFSET
    duration_i = I_DURATION_H / 24
    try:
        # Planet i is told apart by its period, whatever name the archive gives it
        known = [p for p in fetch_ephemerides() if abs(p["period"] - I_PERIOD) > 0.05]
        if not known:
            raise RuntimeError("no ephemerides for the other planets")
        logger.info(f"Masking the other {len(known)} known planets: " + ", ".join(p["name"] for p in known))
    except Exception as error:  # the check of planet i still works without this
        known = []
        logger.warning(f"Could not reach the NASA Exoplanet Archive ({error}); the other planets stay in")

    mask_others = transit_mask(time_bkjd, known)
    mask_i = transit_mask(time_bkjd, [{"period": I_PERIOD, "t0": t0_i, "duration": duration_i}])
    flat = flatten(time_bkjd, flux, mask_others | mask_i, args.window_days)
    keep = ~mask_others
    # Clip only upward outliers (cosmic rays, flares): a dip must never be clipped away
    keep &= flat < 1 + 5 * robust_std(flat[keep])
    t_clean, f_clean = time_bkjd[keep], flat[keep]
    noise = robust_std(f_clean) * 1e6
    logger.info(f"After cleaning: {keep.sum():,} points, noise per point {noise:,.0f} ppm")

    stats = dip_stats(t_clean, f_clean, I_PERIOD, t0_i, duration_i)
    logger.info(f"A single transit of planet i would be a {stats['depth_ppm']:.0f} ppm dip buried in {noise:,.0f} ppm of noise")
    logger.info(f"Folding {days / I_PERIOD:,.0f} orbits on top of each other every {I_PERIOD} days…")
    logger.success(
        f"Kepler-90i: dip of {stats['depth_ppm']:.0f} ppm ({stats['depth_ppm'] / 1e4:.3f} %) "
        f"over {stats['transits']} transits · {stats['sigma']:.1f} sigma"
    )
    rng = np.random.default_rng(args.seed)
    fake_period = I_PERIOD * rng.uniform(0.9, 0.97)
    control = dip_stats(t_clean, f_clean, fake_period, t0_i, duration_i)
    logger.info(f"Control with a made-up period ({fake_period:.3f} days): {control['depth_ppm']:.0f} ppm · {control['sigma']:.1f} sigma")

    ylim = max(3 * stats["depth_ppm"], 150)
    plot_fold(t_clean, f_clean, I_PERIOD, t0_i, args.runs_dir / "kepler90i_fold.png", args.lang, ylim)
    plot_fold(t_clean, f_clean, fake_period, t0_i, args.runs_dir / "control_fold.png", args.lang, ylim)
    hours = phase_days(t_clean, I_PERIOD, t0_i) * 24
    near = np.abs(hours) < 12
    np.savez(args.runs_dir / "fold_data.npz", hours=hours[near], ppm=(f_clean[near] - 1) * 1e6)

    metrics = {
        "quarters": quarters,
        "points": int(len(time_bkjd)),
        "days": round(float(days), 1),
        "masked_planets": [p["name"] for p in known],
        "noise_ppm": round(noise, 1),
        "kepler90i": {"period_days": I_PERIOD, **{k: round(v, 2) if isinstance(v, float) else v for k, v in stats.items()}},
        "control": {"period_days": round(fake_period, 4), **{k: round(v, 2) if isinstance(v, float) else v for k, v in control.items()}},
    }

    if args.search:
        search_flux = f_clean.copy()
        periods, power, peaks = blind_search(t_clean, search_flux, args.max_period)
        plot_periodogram(periods, power, args.runs_dir / "bls_periodogram.png", args.lang)
        np.savez(args.runs_dir / "bls_data.npz", periods=periods, power=power)
        for rank, pk in enumerate(peaks, 1):
            tag = "  ← Kepler-90i" if abs(pk["period"] - I_PERIOD) < 0.01 else ""
            logger.info(f"Blind search, peak {rank}: {pk['period']:.4f} days · SNR {pk['snr']:.1f}{tag}")
        found = next((r for r, pk in enumerate(peaks, 1) if abs(pk["period"] - I_PERIOD) < 0.01), None)
        if found:
            logger.success(f"Without being told the period, the search puts Kepler-90i in position {found}")
        else:
            logger.warning("The blind search does not put Kepler-90i in its top 5: it is that faint")
        metrics["blind_search"] = {"peaks": peaks, "kepler90i_rank": found}

    (args.runs_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    logger.info(f"Done in {time.perf_counter() - start:.0f} s. Figures and metrics in {args.runs_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Kepler-90i, the planet a neural network found, with NASA's own data.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--window-days", type=float, default=1.0, help="length of the detrending window")
    parser.add_argument("--search", action="store_true", help="also search for planets without knowing the period (slower)")
    parser.add_argument("--max-period", type=float, default=40.0, help="longest period for the blind search, in days")
    parser.add_argument("--lang", choices=["es", "en"], default="es", help="language of the figure labels")
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--archive-url", default=None, help="folder with the *_llc.fits files (default: MAST)")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
