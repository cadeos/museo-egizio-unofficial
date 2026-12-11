from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont

STORY_WIDTH = 1080
STORY_HEIGHT = 1920


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_gradient_background(draw: ImageDraw.ImageDraw, width: int, height: int) -> None:
    for y in range(height):
        ratio = y / height
        r = int(24 + ratio * 18)
        g = int(16 + ratio * 12)
        b = int(10 + ratio * 8)
        draw.line([(0, y), (width, y)], fill=(r, g, b))


def _draw_egyptian_border(draw: ImageDraw.ImageDraw, width: int, height: int) -> None:
    gold = (201, 168, 76)
    teal = (58, 125, 125)
    margin = 48
    draw.rectangle(
        [(margin, margin), (width - margin, height - margin)],
        outline=gold,
        width=4,
    )
    draw.rectangle(
        [(margin + 12, margin + 12), (width - margin - 12, height - margin - 12)],
        outline=teal,
        width=2,
    )
    band_h = 6
    for i in range(0, width - 2 * margin, 40):
        x = margin + i
        draw.rectangle([(x, margin - 20), (x + 24, margin - 20 + band_h)], fill=gold)
        draw.rectangle(
            [(x, height - margin + 14), (x + 24, height - margin + 14 + band_h)],
            fill=gold,
        )


def compose_instagram_story(portrait: Image.Image) -> bytes:
    """Incastra il ritratto in un canvas 9:16 stile Instagram Stories."""
    canvas = Image.new("RGB", (STORY_WIDTH, STORY_HEIGHT), (18, 14, 10))
    draw = ImageDraw.Draw(canvas)
    _draw_gradient_background(draw, STORY_WIDTH, STORY_HEIGHT)
    _draw_egyptian_border(draw, STORY_WIDTH, STORY_HEIGHT)

    title_font = _load_font(52, bold=True)
    subtitle_font = _load_font(30)
    footer_font = _load_font(26)
    tag_font = _load_font(24)

    draw.text((STORY_WIDTH // 2, 120), "MUSEO EGIZIO", fill=(201, 168, 76), font=title_font, anchor="mm")
    draw.text(
        (STORY_WIDTH // 2, 185),
        "Il mio ritratto parietale",
        fill=(210, 200, 180),
        font=subtitle_font,
        anchor="mm",
    )

    portrait_rgb = portrait.convert("RGB")
    max_w = STORY_WIDTH - 160
    max_h = STORY_HEIGHT - 520
    portrait_rgb.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
    px = (STORY_WIDTH - portrait_rgb.width) // 2
    py = 260 + (max_h - portrait_rgb.height) // 2

    frame_pad = 16
    draw.rectangle(
        [
            (px - frame_pad, py - frame_pad),
            (px + portrait_rgb.width + frame_pad, py + portrait_rgb.height + frame_pad),
        ],
        outline=(201, 168, 76),
        width=3,
    )
    canvas.paste(portrait_rgb, (px, py))

    draw.text(
        (STORY_WIDTH // 2, STORY_HEIGHT - 200),
        "Prototipo di ricerca · 3x1010",
        fill=(154, 148, 136),
        font=footer_font,
        anchor="mm",
    )
    draw.text(
        (STORY_WIDTH // 2, STORY_HEIGHT - 140),
        "#MuseoEgizio #RitrattoParietale",
        fill=(201, 168, 76),
        font=tag_font,
        anchor="mm",
    )
    draw.text(
        (STORY_WIDTH // 2, STORY_HEIGHT - 90),
        "museoegizio.it",
        fill=(154, 148, 136),
        font=tag_font,
        anchor="mm",
    )

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
