#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont


WIDTH = 1540
HEIGHT = 760
MAP_SIZE = 360
PANEL_Y = 248
PANEL_XS = [72, 590, 1108]
TILE_SIZE = 256


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


FONT_TITLE = load_font(22, True)
FONT_SUB = load_font(16, True)
FONT_CARD = load_font(17, True)
FONT_SMALL = load_font(13)
FONT_TINY = load_font(11)


def lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    lat_rad = math.radians(lat)
    n = 2.0**zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def fetch_tile(z: int, x: int, y: int, cache_dir: Path) -> Image.Image:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"esri_{z}_{x}_{y}.jpg"
    if path.exists():
        return Image.open(path).convert("RGB")
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
    response = requests.get(url, timeout=20)
    response.raise_for_status()
    path.write_bytes(response.content)
    return Image.open(io.BytesIO(response.content)).convert("RGB")


def satellite_basemap(
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    zoom: int,
    cache_dir: Path,
) -> Image.Image:
    x0, y0 = lonlat_to_tile(lon_min, lat_max, zoom)
    x1, y1 = lonlat_to_tile(lon_max, lat_min, zoom)
    tx0, ty0 = math.floor(x0), math.floor(y0)
    tx1, ty1 = math.floor(x1), math.floor(y1)

    mosaic = Image.new("RGB", ((tx1 - tx0 + 1) * TILE_SIZE, (ty1 - ty0 + 1) * TILE_SIZE))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            tile = fetch_tile(zoom, tx, ty, cache_dir)
            mosaic.paste(tile, ((tx - tx0) * TILE_SIZE, (ty - ty0) * TILE_SIZE))

    crop = (
        int((x0 - tx0) * TILE_SIZE),
        int((y0 - ty0) * TILE_SIZE),
        int((x1 - tx0) * TILE_SIZE),
        int((y1 - ty0) * TILE_SIZE),
    )
    return mosaic.crop(crop).resize((MAP_SIZE, MAP_SIZE), Image.Resampling.LANCZOS)


def lerp_color(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def draw_round_rect(draw: ImageDraw.ImageDraw, xy, radius: int, fill, outline=None, width: int = 1) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def draw_metric_card(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, label: str, value: str, color) -> None:
    draw_round_rect(draw, (x, y, x + w, y + 58), 6, fill=(255, 255, 255), outline=(218, 224, 231))
    vb = draw.textbbox((0, 0), value, font=FONT_CARD)
    lb = draw.textbbox((0, 0), label, font=FONT_TINY)
    draw.text((x + (w - (vb[2] - vb[0])) / 2, y + 11), value, fill=color, font=FONT_CARD)
    draw.text((x + (w - (lb[2] - lb[0])) / 2, y + 38), label, fill=(55, 65, 81), font=FONT_TINY)


def heat_overlay(
    grid: np.ndarray,
    max_value: float,
    low: tuple[int, int, int],
    high: tuple[int, int, int],
    alpha: int,
    marker_scale: float,
) -> Image.Image:
    overlay = Image.new("RGBA", (MAP_SIZE, MAP_SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    cell = MAP_SIZE / 66.0
    scaled = np.clip(grid, 0, max_value) / max(max_value, 1e-9)
    for r in range(66):
        for c in range(66):
            v = float(scaled[r, c])
            if v <= 0:
                continue
            color = lerp_color(low, high, v ** 0.55)
            cx = (c + 0.5) * cell
            cy = (r + 0.5) * cell
            half = max(1.0, cell * marker_scale / 2.0)
            x0 = round(cx - half)
            y0 = round(cy - half)
            x1 = round(cx + half)
            y1 = round(cy + half)
            draw.rectangle((x0, y0, x1, y1), fill=(*color, max(38, int(alpha * min(1.0, 0.35 + v)))))
    return overlay


def orient_grid(grid: np.ndarray, mode: str) -> np.ndarray:
    """Map model grid axes to north-up lon/lat image axes.

    Preprocessing stores values as grid[x_idx, y_idx], where x follows longitude
    and y follows latitude. A north-up map image expects row=latitude and
    column=longitude, so the default is a counter-clockwise 90-degree rotation:
    output[row, col] = grid[col, north_to_south_row].
    """
    if mode == "xy_to_lonlat":
        return np.rot90(grid)
    if mode == "raw":
        return grid
    if mode == "rot90":
        return np.rot90(grid)
    if mode == "rot90cw":
        return np.rot90(grid, k=-1)
    if mode == "flipud":
        return np.flipud(grid)
    if mode == "fliplr":
        return np.fliplr(grid)
    raise ValueError(f"Unsupported orientation: {mode}")


def load_sea_mask(
    csv_path: Path | None,
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    orientation: str,
) -> np.ndarray | None:
    if csv_path is None:
        return None
    x_col = "x"
    y_col = "y"

    mask = np.zeros((66, 66), dtype=np.float32)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or x_col not in reader.fieldnames or y_col not in reader.fieldnames:
            raise ValueError(f"Sea grid CSV must contain '{x_col}' and '{y_col}' columns: {csv_path}")
        for row in reader:
            x = float(row[x_col])
            y = float(row[y_col])
            x_idx = int((x - lon_min) / (lon_max - lon_min) * 65)
            y_idx = int((y - lat_min) / (lat_max - lat_min) * 65)
            if 0 <= x_idx < 66 and 0 <= y_idx < 66:
                mask[x_idx, y_idx] = 1.0
    return orient_grid(mask, orientation) > 0


def draw_axes(draw: ImageDraw.ImageDraw, x: int, y: int, lon_min: float, lon_max: float, lat_min: float, lat_max: float) -> None:
    draw.rectangle((x, y, x + MAP_SIZE, y + MAP_SIZE), outline=(238, 241, 246), width=1)
    for i in range(4):
        t = i / 3
        lon = lon_min + (lon_max - lon_min) * t
        px = x + int(MAP_SIZE * t)
        draw.line((px, y + MAP_SIZE, px, y + MAP_SIZE + 5), fill=(80, 90, 105))
        draw.text((px - 20, y + MAP_SIZE + 9), f"{lon:.1f}", fill=(45, 55, 70), font=FONT_TINY)
        lat = lat_max - (lat_max - lat_min) * t
        py = y + int(MAP_SIZE * t)
        draw.line((x - 5, py, x, py), fill=(80, 90, 105))
        draw.text((x - 44, py - 6), f"{lat:.1f}", fill=(45, 55, 70), font=FONT_TINY)
    draw.text((x + MAP_SIZE // 2 - 28, y + MAP_SIZE + 31), "Longitude", fill=(45, 55, 70), font=FONT_TINY)
    draw.text((x - 58, y + MAP_SIZE // 2 - 8), "Latitude", fill=(45, 55, 70), font=FONT_TINY)


def draw_colorbar(draw: ImageDraw.ImageDraw, x: int, y: int, h: int, max_value: float, low, high) -> None:
    for i in range(h):
        t = 1.0 - i / max(1, h - 1)
        draw.line((x, y + i, x + 18, y + i), fill=lerp_color(low, high, t))
    draw.rectangle((x, y, x + 18, y + h), outline=(90, 90, 90), width=1)
    for t in (0.0, 0.5, 1.0):
        yy = y + int(h * (1 - t))
        draw.text((x + 26, yy - 6), f"{max_value * t:.1f}", fill=(45, 55, 70), font=FONT_TINY)


def compose_map_panel(
    basemap: Image.Image,
    grid: np.ndarray,
    max_value: float,
    palette: tuple[tuple[int, int, int], tuple[int, int, int]],
    alpha: int,
    marker_scale: float,
) -> Image.Image:
    panel = basemap.convert("RGBA")
    shade = Image.new("RGBA", panel.size, (0, 20, 35, 84))
    panel = Image.alpha_composite(panel, shade)
    panel = Image.alpha_composite(panel, heat_overlay(grid, max_value, palette[0], palette[1], alpha, marker_scale))
    return panel.convert("RGB")


def frame_for_sample(
    sample: dict,
    frame_no: int,
    total: int,
    channel: str,
    basemap: Image.Image,
    max_value: float,
    max_error: float,
    bounds: tuple[float, float, float, float],
    orientation: str,
    sea_mask: np.ndarray | None,
    marker_scale: float,
) -> Image.Image:
    lon_min, lon_max, lat_min, lat_max = bounds
    actual = orient_grid(np.array(sample[f"actual_{channel}"], dtype=np.float32), orientation)
    pred = orient_grid(np.array(sample[f"pred_{channel}"], dtype=np.float32), orientation)
    if sea_mask is not None:
        actual = np.where(sea_mask, actual, 0.0)
        pred = np.where(sea_mask, pred, 0.0)
    error = np.abs(actual - pred)
    stats = sample["stats"]

    img = Image.new("RGB", (WIDTH, HEIGHT), (246, 248, 251))
    draw = ImageDraw.Draw(img)
    draw_round_rect(draw, (12, 12, WIDTH - 12, HEIGHT - 12), 8, fill=(255, 255, 255), outline=(224, 228, 234))
    draw.text((34, 30), f"v16 {channel.capitalize()} Density on Satellite Basemap", fill=(31, 41, 55), font=FONT_TITLE)
    draw.text((34, 60), f"Frame {frame_no:02d}/{total} · Sample {sample['index']} · lon {lon_min:.1f}-{lon_max:.1f}, lat {lat_min:.1f}-{lat_max:.1f}", fill=(75, 85, 99), font=FONT_SMALL)

    cards = [
        ("MAE", f"{stats[f'mae_{channel}']:.4f}", (0, 89, 255)),
        ("RMSE", f"{stats[f'rmse_{channel}']:.4f}", (151, 113, 0)),
        ("Corr", f"{stats[f'corr_{channel}']:.4f}", (0, 128, 75)),
        ("R2", f"{stats[f'r2_{channel}']:.4f}", (0, 89, 255)),
        ("SSIM", f"{stats[f'ssim_{channel}']:.4f}", (0, 128, 75)),
        ("F1", f"{stats[f'f1_{channel}']:.4f}", (116, 78, 255)),
    ]
    for i, (label, value, color) in enumerate(cards):
        draw_metric_card(draw, 34 + i * 150, 108, 132, label, value, color)

    panels = [
        ("Actual", actual, max_value, ((255, 242, 190), (220, 0, 0)), 182),
        ("Predicted", pred, max_value, ((210, 246, 224), (0, 190, 80)), 182),
        ("|Error|", error, max_error, ((255, 232, 232), (255, 28, 28)), 192),
    ]
    for i, (title, grid, vmax, palette, alpha) in enumerate(panels):
        x = PANEL_XS[i]
        title_color = [(0, 89, 255), (0, 137, 67), (225, 29, 39)][i]
        tb = draw.textbbox((0, 0), title, font=FONT_SUB)
        draw.text((x + (MAP_SIZE - (tb[2] - tb[0])) / 2, PANEL_Y - 32), title, fill=title_color, font=FONT_SUB)
        draw.line((x, PANEL_Y - 10, x + MAP_SIZE, PANEL_Y - 10), fill=title_color, width=2)
        map_img = compose_map_panel(basemap, grid, vmax, palette, alpha, marker_scale)
        img.paste(map_img, (x, PANEL_Y))
        draw_axes(draw, x, PANEL_Y, lon_min, lon_max, lat_min, lat_max)
        draw_colorbar(draw, x + MAP_SIZE + 24, PANEL_Y, MAP_SIZE, vmax, palette[0], palette[1])

    draw.text(
        (34, HEIGHT - 42),
        "Satellite imagery: Esri World Imagery. Grid values are inverse-transformed; land cells are masked with the Busan sea-grid definition.",
        fill=(90, 100, 115),
        font=FONT_SMALL,
    )
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate satellite overlay actual-vs-predicted timeline GIF.")
    parser.add_argument("--input", required=True, type=Path, help="Path to eval_compare.json.")
    parser.add_argument("--output", required=True, type=Path, help="Output GIF path.")
    parser.add_argument("--channel", choices=("inflow", "outflow"), default="inflow")
    parser.add_argument("--duration", type=int, default=220)
    parser.add_argument("--zoom", type=int, default=10)
    parser.add_argument("--lon-min", type=float, default=128.2)
    parser.add_argument("--lon-max", type=float, default=129.4)
    parser.add_argument("--lat-min", type=float, default=34.2)
    parser.add_argument("--lat-max", type=float, default=35.4)
    parser.add_argument("--scale-percentile", type=float, default=99.8)
    parser.add_argument("--cache-dir", type=Path, default=Path(".tile-cache"))
    parser.add_argument("--sea-grid-csv", type=Path, default=None, help="CSV containing sea grid center x/y coordinates.")
    parser.add_argument("--marker-scale", type=float, default=0.55, help="Fraction of a grid cell used for each overlay marker.")
    parser.add_argument(
        "--orientation",
        choices=("xy_to_lonlat", "raw", "rot90", "rot90cw", "flipud", "fliplr"),
        default="xy_to_lonlat",
        help="How to orient model grids before overlaying on the north-up map.",
    )
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    samples = data["samples"]
    actual_values = [orient_grid(np.array(s[f"actual_{args.channel}"], dtype=np.float32), args.orientation) for s in samples]
    pred_values = [orient_grid(np.array(s[f"pred_{args.channel}"], dtype=np.float32), args.orientation) for s in samples]
    sea_mask = load_sea_mask(args.sea_grid_csv, args.lon_min, args.lon_max, args.lat_min, args.lat_max, args.orientation)
    if sea_mask is not None:
        actual_values = [np.where(sea_mask, v, 0.0) for v in actual_values]
        pred_values = [np.where(sea_mask, v, 0.0) for v in pred_values]
    combined = np.concatenate([v.reshape(-1) for pair in zip(actual_values, pred_values) for v in pair])
    errors = np.concatenate([np.abs(a - p).reshape(-1) for a, p in zip(actual_values, pred_values)])
    max_value = max(float(np.percentile(combined, args.scale_percentile)), 1e-6)
    max_error = max(float(np.percentile(errors, args.scale_percentile)), 1e-6)
    bounds = (args.lon_min, args.lon_max, args.lat_min, args.lat_max)

    basemap = satellite_basemap(args.lon_min, args.lon_max, args.lat_min, args.lat_max, args.zoom, args.cache_dir)
    frames = [
        frame_for_sample(
            sample,
            i + 1,
            len(samples),
            args.channel,
            basemap,
            max_value,
            max_error,
            bounds,
            args.orientation,
            sea_mask,
            args.marker_scale,
        )
        for i, sample in enumerate(samples)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=args.duration,
        loop=0,
        optimize=True,
        disposal=2,
    )
    print(f"Wrote {args.output} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
