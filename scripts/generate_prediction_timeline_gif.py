#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH = 1500
HEIGHT = 760
GRID_SIZE = 264
CELL = GRID_SIZE // 66
PANEL_Y = 300
PANEL_GAP = 58
PANEL_XS = [250, 618, 986]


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


FONT_TITLE = load_font(22, bold=True)
FONT_SUB = load_font(16, bold=True)
FONT_CARD = load_font(18, bold=True)
FONT_SMALL = load_font(13)
FONT_TINY = load_font(11)


def lerp_color(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def draw_round_rect(draw: ImageDraw.ImageDraw, xy, radius: int, fill, outline=None, width: int = 1) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def draw_badge(draw: ImageDraw.ImageDraw, x: int, y: int, text: str) -> None:
    bbox = draw.textbbox((0, 0), text, font=FONT_SMALL)
    w = bbox[2] - bbox[0] + 22
    draw_round_rect(draw, (x, y, x + w, y + 28), 5, fill=(226, 248, 239))
    draw.text((x + 11, y + 7), text, fill=(0, 120, 82), font=FONT_SMALL)


def draw_metric_card(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    label: str,
    value: str,
    color: tuple[int, int, int],
) -> None:
    draw_round_rect(draw, (x, y, x + w, y + 62), 6, fill=(255, 255, 255), outline=(220, 225, 230))
    vb = draw.textbbox((0, 0), value, font=FONT_CARD)
    lb = draw.textbbox((0, 0), label, font=FONT_TINY)
    draw.text((x + (w - (vb[2] - vb[0])) / 2, y + 13), value, fill=color, font=FONT_CARD)
    draw.text((x + (w - (lb[2] - lb[0])) / 2, y + 41), label, fill=(55, 65, 81), font=FONT_TINY)


def draw_heatmap(
    img: Image.Image,
    x: int,
    y: int,
    grid: np.ndarray,
    max_value: float,
    base: tuple[int, int, int],
    strong: tuple[int, int, int],
) -> None:
    draw = ImageDraw.Draw(img)
    draw_round_rect(draw, (x - 1, y - 1, x + GRID_SIZE + 1, y + GRID_SIZE + 1), 4, fill=(250, 252, 255), outline=(222, 226, 232))
    clipped = np.clip(grid, 0, max_value)
    scaled = clipped / max(max_value, 1e-9)
    for r in range(66):
        for c in range(66):
            v = float(scaled[r, c])
            if v <= 0:
                continue
            color = lerp_color(base, strong, min(1.0, v ** 0.55))
            draw.rectangle(
                (x + c * CELL, y + r * CELL, x + (c + 1) * CELL - 1, y + (r + 1) * CELL - 1),
                fill=color,
            )


def colorbar(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, max_value: float, base, strong) -> None:
    draw.text((x - 48, y - 1), "0", fill=(82, 92, 107), font=FONT_TINY)
    for i in range(w):
        t = i / max(1, w - 1)
        draw.line((x + i, y, x + i, y + 12), fill=lerp_color(base, strong, t))
    draw_round_rect(draw, (x, y, x + w, y + 12), 3, fill=None, outline=None)
    label = f"{max_value:.2f}"
    bbox = draw.textbbox((0, 0), label, font=FONT_TINY)
    draw.text((x + w + 18, y - 1), label, fill=(82, 92, 107), font=FONT_TINY)


def frame_for_sample(sample: dict, frame_no: int, total: int, channel: str, max_value: float, max_error: float) -> Image.Image:
    actual = np.array(sample[f"actual_{channel}"], dtype=np.float32)
    pred = np.array(sample[f"pred_{channel}"], dtype=np.float32)
    error = np.abs(actual - pred)
    stats = sample["stats"]

    img = Image.new("RGB", (WIDTH, HEIGHT), (246, 248, 251))
    draw = ImageDraw.Draw(img)

    draw_round_rect(draw, (12, 12, WIDTH - 12, HEIGHT - 12), 8, fill=(255, 255, 255), outline=(224, 228, 234))
    draw.rectangle((12, 12, 17, 52), fill=(0, 150, 94))
    title = f"v16: {channel.capitalize()} Grid Timeline (66x66)"
    draw.text((30, 27), title, fill=(0, 145, 90), font=FONT_TITLE)
    draw_badge(
        draw,
        560,
        24,
        f"Frame {frame_no:02d}/{total}  |  Sample {sample['index']}  |  MAE {stats[f'mae_{channel}']:.4f}",
    )

    card_y = 104
    card_w = 159
    metric_items = [
        ("MAE", f"{stats[f'mae_{channel}']:.4f}", (0, 89, 255)),
        ("RMSE", f"{stats[f'rmse_{channel}']:.4f}", (151, 113, 0)),
        ("Correlation", f"{stats[f'corr_{channel}']:.4f}", (0, 128, 75)),
        ("R2", f"{stats[f'r2_{channel}']:.4f}", (0, 89, 255)),
        ("SSIM", f"{stats[f'ssim_{channel}']:.4f}", (0, 128, 75)),
        ("Occupancy F1", f"{stats[f'f1_{channel}']:.4f}", (116, 78, 255)),
        ("NonZero Actual", f"{int(stats['nonzero_actual'])}", (0, 0, 0)),
        ("NonZero Pred", f"{int(stats['nonzero_pred'])}", (0, 0, 0)),
    ]
    for i, (label, value, color) in enumerate(metric_items):
        draw_metric_card(draw, 28 + i * (card_w + 16), card_y, card_w, label, value, color)

    headings = [
        ("Actual (real grid)", (0, 89, 255), PANEL_XS[0]),
        ("Predicted", (0, 137, 67), PANEL_XS[1]),
        ("|Error|", (225, 29, 39), PANEL_XS[2]),
    ]
    for text, color, x in headings:
        bbox = draw.textbbox((0, 0), text, font=FONT_SUB)
        draw.text((x + (GRID_SIZE - (bbox[2] - bbox[0])) / 2, PANEL_Y - 36), text, fill=color, font=FONT_SUB)
        draw.line((x - 38, PANEL_Y - 14, x + GRID_SIZE + 38, PANEL_Y - 14), fill=color, width=2)

    draw_heatmap(img, PANEL_XS[0], PANEL_Y, actual, max_value, (230, 238, 255), (37, 99, 235))
    draw_heatmap(img, PANEL_XS[1], PANEL_Y, pred, max_value, (226, 248, 234), (34, 197, 94))
    draw_heatmap(img, PANEL_XS[2], PANEL_Y, error, max_error, (255, 235, 235), (255, 35, 35))

    colorbar(draw, PANEL_XS[0] + 24, PANEL_Y + GRID_SIZE + 26, 200, max_value, (230, 238, 255), (37, 99, 235))
    colorbar(draw, PANEL_XS[1] + 24, PANEL_Y + GRID_SIZE + 26, 200, max_value, (226, 248, 234), (34, 197, 94))
    colorbar(draw, PANEL_XS[2] + 24, PANEL_Y + GRID_SIZE + 26, 200, max_error, (255, 235, 235), (255, 35, 35))

    note = "Actual and predicted grids are shown after inverse transform and serving-style thresholding."
    draw.text((30, HEIGHT - 48), note, fill=(90, 100, 115), font=FONT_SMALL)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate actual-vs-predicted traffic grid timeline GIF.")
    parser.add_argument("--input", required=True, type=Path, help="Path to eval_compare.json.")
    parser.add_argument("--output", required=True, type=Path, help="Output GIF path.")
    parser.add_argument("--channel", choices=("inflow", "outflow"), default="inflow")
    parser.add_argument("--duration", type=int, default=180, help="Frame duration in milliseconds.")
    parser.add_argument("--scale-percentile", type=float, default=99.8, help="Robust percentile for heatmap clipping.")
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    samples = data["samples"]
    actual_values = [np.array(s[f"actual_{args.channel}"], dtype=np.float32) for s in samples]
    pred_values = [np.array(s[f"pred_{args.channel}"], dtype=np.float32) for s in samples]
    combined = np.concatenate([v.reshape(-1) for pair in zip(actual_values, pred_values) for v in pair])
    errors = np.concatenate([np.abs(a - p).reshape(-1) for a, p in zip(actual_values, pred_values)])
    max_value = float(np.percentile(combined, args.scale_percentile))
    max_error = float(np.percentile(errors, args.scale_percentile))
    max_value = max(max_value, 1e-6)
    max_error = max(max_error, 1e-6)

    frames = [
        frame_for_sample(sample, i + 1, len(samples), args.channel, max_value, max_error)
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
