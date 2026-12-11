import urllib.request
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

ASSETS_DIR = Path(__file__).parent / "assets"

# NASA Blue Marble: Next Generation (topography and bathymetry, July 2004), 5400 x 2700, equirectangular.
# NASA imagery and texture maps are generally not subject to copyright in the US; credit: NASA Earth Observatory.
TEXTURE_URL = (
    "https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/"
    "bmng-topography-bathymetry/july/world.topo.bathy.200407.3x5400x2700.jpg"
)
TEXTURE_PATH = ASSETS_DIR / "blue_marble_july_5400x2700.jpg"

MAX_RENDER_RADIUS = 320  # the visible half of a 2048 px texture is ~1024 px across: more is wasted
ATMOSPHERE = np.array([255, 200, 120], dtype=np.float32)  # light blue, in BGR


def download(url: str, path: Path) -> Path:
    """Download `url` to `path` once; later runs reuse the file."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Downloading {path.name} (only the first time)...")
    partial = path.with_name(path.name + ".part")
    try:
        urllib.request.urlretrieve(url, partial)
    except OSError as error:
        raise SystemExit(f"Could not download {url} ({error}). Download it by hand and save it as {path}") from error
    partial.replace(path)
    logger.info(f"Saved {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def rot_x(angle: float) -> np.ndarray:
    """Rotation about the camera's horizontal axis (tilts the globe up or down)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(angle: float) -> np.ndarray:
    """Rotation about the vertical axis (spins the globe left or right)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def facing(lat_deg: float, lon_deg: float) -> np.ndarray:
    """Orientation that puts (lat, lon) in the middle of the globe, with north up."""
    return rot_x(np.radians(lat_deg)) @ rot_y(-np.radians(lon_deg))


def orthonormalise(rotation: np.ndarray) -> np.ndarray:
    """Thousands of small products drift away from a true rotation; snap it back."""
    u, _, vt = np.linalg.svd(rotation)
    return u @ vt


class Earth:
    """
    Draws a textured sphere without any 3D engine: for every pixel of a disc, work out which point of the
    sphere it shows, turn it into latitude and longitude, and read that pixel of the flat map.
    """

    def __init__(self, texture_path: Path, texture_width: int = 2048) -> None:
        texture = cv2.imread(str(texture_path))
        if texture is None:
            raise SystemExit(f"Could not read the texture {texture_path}")
        height = texture_width // 2
        self.texture = cv2.resize(texture, (texture_width, height), interpolation=cv2.INTER_AREA)
        self.sun = np.array([-0.45, 0.5, 0.74])  # light from the upper left, in front
        self.sun /= np.linalg.norm(self.sun)
        self._grids: dict[int, dict] = {}
        logger.info(f"Texture {texture_path.name}: {texture.shape[1]}x{texture.shape[0]} -> {texture_width}x{height}")

    def _grid(self, radius: int) -> dict:
        """Everything that depends only on the size of the globe, computed once per radius."""
        if radius in self._grids:
            return self._grids[radius]
        pad = int(radius * 0.12) + 2  # room for the glow of the atmosphere
        size = 2 * (radius + pad)
        coords = (np.arange(size) - size / 2 + 0.5) / radius
        x, y = np.meshgrid(coords, coords)
        rho = np.sqrt(x**2 + y**2)
        inside = np.flatnonzero(rho < 1.0)
        xi, yi = x.ravel()[inside], y.ravel()[inside]
        z = np.sqrt(np.clip(1.0 - xi**2 - yi**2, 0.0, 1.0))
        normals = np.stack([xi, -yi, z], axis=1)  # camera space: x right, y up, z towards the viewer

        light = np.clip(normals @ self.sun, 0.0, 1.0)
        half_vector = self.sun + np.array([0.0, 0.0, 1.0])
        half_vector /= np.linalg.norm(half_vector)
        grid = {
            "size": size,
            "inside": inside,
            "normals": normals.astype(np.float32),
            "shade": (0.14 + 0.95 * light).astype(np.float32),
            "specular": (np.clip(normals @ half_vector, 0.0, 1.0) ** 40).astype(np.float32),
            "fresnel": ((1.0 - z) ** 2.2).astype(np.float32),
            "light": light.astype(np.float32),
            # Soft edge of the disc (anti-aliasing) and a halo just outside it
            "edge": np.clip((1.0 - rho) * radius + 0.5, 0.0, 1.0).astype(np.float32),
            "halo": (np.exp(-(((rho - 1.0) / 0.05) ** 2)) * (rho >= 1.0) * 0.55).astype(np.float32),
        }
        self._grids[radius] = grid
        return grid

    def render(self, rotation: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
        """Return a square BGR image of the globe (uint8) and its alpha (float32 from 0 to 1)."""
        g = self._grid(radius)
        # The camera sees the normal n; the point of the map behind it is R^T n (rows: N @ R)
        points = g["normals"] @ rotation.astype(np.float32)
        lon = np.arctan2(points[:, 0], points[:, 2])
        lat = np.arcsin(np.clip(points[:, 1], -1.0, 1.0))
        h, w = self.texture.shape[:2]
        map_x = ((lon / (2 * np.pi) + 0.5) * w - 0.5).astype(np.float32)
        map_y = ((0.5 - lat / np.pi) * h - 0.5).astype(np.float32)
        # cv2.remap wants 2D maps under 32767 px per side: lay the list of pixels out in rows of 1024
        n = len(map_x)
        rows = -(-n // 1024)
        maps = [np.resize(m, rows * 1024).reshape(rows, 1024) for m in (map_x, map_y)]
        colour = cv2.remap(self.texture, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        colour = colour.reshape(-1, 3)[:n].astype(np.float32)

        # Day side lit by the sun, sunlight glinting on the sea, blue air towards the rim
        sea = np.clip((colour[:, 0] - colour[:, 2]) / 40.0, 0.0, 1.0)
        colour = colour * g["shade"][:, None] + (g["specular"] * sea * 100.0)[:, None]
        rim = (g["fresnel"] * (0.25 + 0.75 * g["light"]))[:, None]
        colour = colour * (1.0 - 0.6 * rim) + ATMOSPHERE * rim

        size = g["size"]
        image = np.empty((size * size, 3), dtype=np.float32)
        image[:] = ATMOSPHERE
        image[g["inside"]] = colour
        alpha = np.maximum(g["edge"], g["halo"])
        return np.clip(image, 0, 255).astype(np.uint8).reshape(size, size, 3), alpha

    def draw(self, frame: np.ndarray, rotation: np.ndarray, centre: tuple[float, float], radius: float,
             opacity: float = 1.0) -> np.ndarray:
        """Paste the globe on `frame` (in place), centred on `centre`."""
        # Draw at a few fixed sizes (up to MAX_RENDER_RADIUS) and scale the picture: the texture has no more
        # detail than that, and the per-size grids are computed only once even while zooming
        radius = max(8.0, float(radius))
        render_radius = int(min(radius, MAX_RENDER_RADIUS) // 16 * 16) or 8
        image, alpha = self.render(rotation, render_radius)
        if render_radius != radius:
            size = int(round(image.shape[0] * radius / render_radius))
            image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
            alpha = cv2.resize(alpha, (size, size), interpolation=cv2.INTER_LINEAR)
        size = image.shape[0]
        x0, y0 = int(round(centre[0])) - size // 2, int(round(centre[1])) - size // 2
        fx0, fy0 = max(x0, 0), max(y0, 0)
        fx1, fy1 = min(x0 + size, frame.shape[1]), min(y0 + size, frame.shape[0])
        if fx1 <= fx0 or fy1 <= fy0:
            return frame
        crop = (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0))
        a = np.ascontiguousarray(alpha[crop]) * np.float32(opacity)
        region = frame[fy0:fy1, fx0:fx1]
        frame[fy0:fy1, fx0:fx1] = cv2.blendLinear(np.ascontiguousarray(image[crop]), region, a, 1.0 - a)
        return frame
