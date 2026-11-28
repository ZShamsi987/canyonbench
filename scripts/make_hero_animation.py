"""Render the README hero animation: one site seen from 3 km to 24 km, then the road removed.

The camera view at an intermediate altitude is composited from the four rendered nadir
views (each view is pasted at its true ground footprint, finest on top), so every pixel
shown comes from a real render. The loupe shows a 240 m stretch of road area-averaged to
the ground sample distance of the current altitude, which is how the renderer
downsamples its 2 m working grid. The answers shown are the models' recorded answers
for this site from the follow-up runs.

Usage (with a canyonbench-data checkout next to this repository):
    python scripts/make_hero_animation.py --data-root ../canyonbench-data --out docs/media/hero.gif

The GIF in docs/media was encoded from the PNG frames (--frames-dir) with ffmpeg's
palettegen/paletteuse filters, which compress satellite texture far better than Pillow.
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FOV_DEG = 40.0
SENSOR_PX = 1024
ROAD_WIDTH_M = (
    12.0  # nominal width of this site's road (5.63 px at 3 km, as in the paper's Fig. A1)
)
ALTITUDES_KM = (3, 8, 16, 24)

VIEW = 420
PANEL_X = 30 + VIEW + 36
W, H = PANEL_X + 440, 508
VERMILLION = (213, 94, 0)
BLUE = (0, 114, 178)
INK = (28, 28, 30)
MUTED = (110, 110, 116)
RULE = (222, 222, 226)
PAPER = (255, 255, 255)
YELLOW = (240, 228, 66)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    index = 1 if bold else 0
    return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size, index=index)


def footprint_m(altitude_km: float) -> float:
    return 2 * altitude_km * 1000 * math.tan(math.radians(FOV_DEG / 2))


def gsd(altitude_km: float) -> float:
    return footprint_m(altitude_km) / SENSOR_PX


def composite_view(views: dict[int, np.ndarray], altitude_km: float) -> np.ndarray:
    """Camera view at ``altitude_km``, built from the renders that cover it."""
    target = footprint_m(altitude_km)
    canvas = np.zeros((VIEW, VIEW, 3), np.float32)
    for alt in sorted(views, reverse=True):
        image = views[alt]
        side_px = image.shape[0]
        size = VIEW * footprint_m(alt) * side_px / SENSOR_PX / target
        if size < 24:
            continue
        if alt == max(views) and size < VIEW:
            # The coarsest render always fills the frame (it is at most 0.4% short after the trim).
            canvas = cv2.resize(image, (VIEW, VIEW), interpolation=cv2.INTER_AREA).astype(
                np.float32
            )
        elif size >= VIEW:
            # Crop the part of this render that falls inside the frame, then resize.
            keep = side_px * VIEW / size
            lo = (side_px - keep) / 2
            crop = image[int(lo) : math.ceil(lo + keep), int(lo) : math.ceil(lo + keep)]
            canvas = cv2.resize(crop, (VIEW, VIEW), interpolation=cv2.INTER_AREA).astype(np.float32)
        else:
            side = round(size)
            patch = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
            off = (VIEW - side) // 2
            # Feather the seam by two pixels so nested renders blend.
            alpha = np.ones((side, side, 1), np.float32)
            ramp = np.minimum(np.arange(side), np.arange(side)[::-1])
            edge = np.clip(np.minimum.outer(ramp, ramp) / 2.0, 0, 1)[..., None]
            alpha *= edge
            region = canvas[off : off + side, off : off + side]
            canvas[off : off + side, off : off + side] = region * (1 - alpha) + patch * alpha
    return np.clip(canvas, 0, 255).astype(np.uint8)


def loupe(fine: np.ndarray, altitude_km: float, centre: tuple[int, int], size: int) -> Image.Image:
    """A 240 m road stretch at the ground sample distance of ``altitude_km``."""
    extent_m = 240.0
    fine_gsd = gsd(3)
    half = round(extent_m / fine_gsd / 2)
    cx, cy = centre
    crop = fine[cy - half : cy + half, cx - half : cx + half]
    n = max(2, round(extent_m / gsd(altitude_km)))
    coarse = cv2.resize(crop, (n, n), interpolation=cv2.INTER_AREA)
    big = Image.fromarray(coarse).resize((size, size), Image.NEAREST)
    if n <= 48:
        draw = ImageDraw.Draw(big)
        step = size / n
        for i in range(1, n):
            p = round(i * step)
            draw.line([(p, 0), (p, size)], fill=(255, 255, 255), width=1)
            draw.line([(0, p), (size, p)], fill=(255, 255, 255), width=1)
    return big


def chip(
    draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, colour: tuple[int, int, int]
) -> int:
    f = font(17, bold=True)
    x, y = xy
    w = int(draw.textlength(text, font=f)) + 20
    draw.rounded_rectangle([x, y, x + w, y + 30], radius=15, fill=colour)
    draw.text((x + 10, y + 6), text, font=f, fill=PAPER)
    return w


def frame(
    views: dict[int, np.ndarray],
    altitude_km: float,
    loupe_centre: tuple[int, int],
    answers: str | None,
    fine_override: np.ndarray | None = None,
    caption: str | None = None,
) -> Image.Image:
    img = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(img)
    if fine_override is not None:
        view = cv2.resize(fine_override, (VIEW, VIEW), interpolation=cv2.INTER_AREA)
    else:
        view = composite_view(views, altitude_km)
    img.paste(Image.fromarray(view), (30, 50))
    draw.rectangle([29, 49, 30 + VIEW, 50 + VIEW], outline=RULE, width=1)
    title = "CanyonBench-Trace"
    draw.text((30, 16), title, font=font(20, bold=True), fill=INK)
    sub_x = 30 + int(draw.textlength(title, font=font(20, bold=True))) + 12
    draw.text(
        (sub_x, 18), "one site in Arizona, seen through a virtual camera", font=font(17), fill=MUTED
    )

    x0 = PANEL_X
    width_px = ROAD_WIDTH_M / gsd(altitude_km)
    draw.text((x0, 52), f"{altitude_km:4.1f} km", font=font(54, bold=True), fill=INK)
    draw.text(
        (x0, 116),
        f"altitude above ground   ·   {gsd(altitude_km):4.1f} m per pixel",
        font=font(17),
        fill=MUTED,
    )

    # Apparent-width gauge: log scale from 0.5 to 8 px, with the one-pixel limit marked.
    gy = 168
    gx0, gx1 = x0, W - 40
    draw.text((x0, gy - 2), "road width in the image", font=font(17), fill=INK)
    status = "resolved" if width_px >= 2 else ("marginal" if width_px >= 1 else "below one pixel")
    colour = INK if width_px >= 1 else VERMILLION
    label = f"{width_px:.2f} px  ·  {status}"
    draw.text(
        (gx1 - draw.textlength(label, font=font(17, bold=True)), gy - 2),
        label,
        font=font(17, bold=True),
        fill=colour,
    )

    def gx(px: float) -> float:
        return gx0 + (math.log(px) - math.log(0.5)) / (math.log(8) - math.log(0.5)) * (gx1 - gx0)

    bar_y = gy + 30
    draw.rectangle([gx0, bar_y, gx(1.0), bar_y + 10], fill=(250, 226, 208))
    draw.rectangle([gx(1.0), bar_y, gx1, bar_y + 10], fill=(234, 236, 240))
    draw.line([(gx(1.0), bar_y - 6), (gx(1.0), bar_y + 16)], fill=VERMILLION, width=2)
    draw.text((gx(1.0) - 18, bar_y + 18), "1 px", font=font(14), fill=VERMILLION)
    marker = gx(min(max(width_px, 0.5), 8))
    draw.ellipse([marker - 8, bar_y - 3, marker + 8, bar_y + 13], fill=colour)

    ly = 248
    size = 196
    draw.text((x0, ly), "the same 240 m of road, one square per pixel", font=font(15), fill=MUTED)
    fine = fine_override if fine_override is not None else views[3]
    lp = loupe(fine, altitude_km, loupe_centre, size)
    img.paste(lp, (x0, ly + 24))
    draw.rectangle([x0 - 1, ly + 23, x0 + size, ly + 24 + size], outline=RULE, width=1)

    tx = x0 + size + 22
    if answers:
        draw.text((tx, ly + 22), "Six VLMs asked:", font=font(16), fill=MUTED)
        draw.text((tx, ly + 44), "“Is a road visible?”", font=font(19, bold=True), fill=INK)
        chip(draw, (tx, ly + 84), answers, VERMILLION)
    if caption:
        lines = caption.split("\n")
        for i, line in enumerate(lines):
            draw.text(
                (tx, ly + 140 + 22 * i),
                line,
                font=font(16, bold=i == 0),
                fill=INK if i == 0 else MUTED,
            )
    draw.text(
        (30, H - 30),
        "Every view and its road mask go through one transform, so the road can be thinned "
        "or removed exactly where the map puts it.",
        font=font(14),
        fill=MUTED,
    )
    return img


def _blend(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return (a.astype(np.float32) * (1 - t) + b.astype(np.float32) * t).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, required=True, help="a canyonbench-data checkout")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--frames-dir",
        type=Path,
        help="write PNG frames and an ffmpeg concat list instead of a GIF",
    )
    args = parser.parse_args()
    inputs = args.data_root / "followup" / "figure_inputs"
    site_dir = inputs / "site_0115"
    removal_dir = inputs / "removal" / "site_0115" / "view_a3km_nadir"

    # Renders carry a darker one-pixel rim where the footprint edge is partially
    # covered; trim it so nested views do not show seams.
    trim = 2
    views = {
        a: np.array(Image.open(site_dir / f"view_a{a}km_nadir" / "rgb.png").convert("RGB"))[
            trim:-trim, trim:-trim
        ]
        for a in ALTITUDES_KM
    }
    removed = np.array(Image.open(removal_dir / "rm3.png").convert("RGB"))[trim:-trim, trim:-trim]
    centre = (425 - trim, 200 - trim)  # a straight stretch of the north-south road in the 3 km view

    # Recorded answers of the six VLMs on this site's unedited nadir views (committed answers).
    # At 3 km one model's unedited reply was malformed, so five answers were committed.
    answers = {3: "5 of 5 say yes", 8: "6 of 6 say yes", 16: "6 of 6 say yes", 24: "6 of 6 say yes"}

    frames: list[Image.Image] = []
    durations: list[int] = []

    def add(img: Image.Image, ms: int) -> None:
        frames.append(img)
        durations.append(ms)

    add(frame(views, 3, centre, answers[3]), 1600)
    stops = list(ALTITUDES_KM)
    for lo, hi in itertools.pairwise(stops):
        steps = 8
        for i in range(1, steps + 1):
            alt = math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * i / steps)
            add(frame(views, alt, centre, None), 70)
        add(frame(views, hi, centre, answers[hi]), 1300 if hi < 24 else 2400)
    # Descend back to 3 km quickly.
    for i in range(1, 9):
        alt = math.exp(math.log(24) + (math.log(3) - math.log(24)) * i / 8)
        add(frame(views, alt, centre, None), 55)
    add(frame(views, 3, centre, answers[3]), 900)
    # Remove the mapped road and show that the answers stay.
    for i in range(1, 7):
        t = i / 6
        add(frame(views, 3, centre, None, fine_override=_blend(views[3], removed, t)), 90)
    add(
        frame(
            views,
            3,
            centre,
            "still 6 of 6 say yes",
            fine_override=removed,
            caption=(
                "Mapped road removed.\nThe matched filter no longer\ndetects it; the answers stay."
            ),
        ),
        3600,
    )

    if args.frames_dir is not None:
        # Hand the frames to ffmpeg (palettegen/paletteuse), which compresses far better.
        args.frames_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        for k, (img, ms) in enumerate(zip(frames, durations, strict=True)):
            name = f"f{k:03d}.png"
            img.save(args.frames_dir / name)
            lines += [f"file '{name}'", f"duration {ms / 1000:.3f}"]
        lines.append(f"file 'f{len(frames) - 1:03d}.png'")
        (args.frames_dir / "frames.txt").write_text("\n".join(lines) + "\n")
        return

    # One shared palette keeps the GIF small and free of frame-to-frame colour flicker.
    picks = (0, len(frames) // 4, len(frames) // 2, len(frames) - 1)
    sample = Image.new("RGB", (W, H * len(picks)))
    for k, idx in enumerate(picks):
        sample.paste(frames[idx], (0, H * k))
    palette = sample.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    quantised = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    quantised[0].save(
        args.out,
        save_all=True,
        append_images=quantised[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )
    print(f"{args.out}: {len(frames)} frames, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
