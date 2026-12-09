#!/usr/bin/env python3
"""Astral Age Sprint — procedural vertical video generator.

Makes a 45s, 1080x1920, 24fps vertical video (8 shots) for the make.fun
bounty "Astral Age Sprint: One Minute of Star Magic". Every pixel is drawn
by this program (PIL + numpy), every sound synthesised by it (numpy sine
pads). No network, no stock footage, no borrowed art/music.

Outputs (in this directory):
  video.mp4   H.264 + AAC, 1080x1920, 45s
  keyframes.jpg  8-still sheet, made with the exact commands from RULES.txt
  audio.wav   intermediate synth-pad track (kept for inspection)

Run:  python3 make_video.py
"""
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1080, 1920
OW, OH = 1152, 2048          # overscan canvas (room for slow zoom/pan)
FPS = 24
DUR = 45.0
N_SHOTS = 8
SHOT = DUR / N_SHOTS         # 5.625 s
FPSHOT = int(SHOT * FPS)     # 135 frames per shot
TOTAL = FPSHOT * N_SHOTS     # 1080 frames
SR = 44100
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


# ---------------------------------------------------------------- helpers
def vgrad(w, h, stops):
    """Vertical gradient. stops: list of (pos 0..1, (r,g,b))."""
    ys = np.linspace(0.0, 1.0, h)
    pos = np.array([s[0] for s in stops], dtype=np.float64)
    cols = np.array([s[1] for s in stops], dtype=np.float32)
    r = np.interp(ys, pos, cols[:, 0])
    g = np.interp(ys, pos, cols[:, 1])
    b = np.interp(ys, pos, cols[:, 2])
    row = np.stack([r, g, b], axis=1).astype(np.uint8)
    arr = np.repeat(row[:, None, :], w, axis=1)
    return Image.fromarray(arr, "RGB")


def screen_blend(base, over):
    a = np.asarray(base).astype(np.float32)
    b = np.asarray(over).astype(np.float32)
    out = 255.0 - (255.0 - a) * (255.0 - b) / 255.0
    return Image.fromarray(out.astype(np.uint8), "RGB")


def nebula(w, h, rng, palette, n=30, blur=26, scale=4):
    """Soft coloured gas clouds: blobs on a small canvas, blurred, upscaled."""
    sw, sh = max(8, w // scale), max(8, h // scale)
    img = Image.new("RGB", (sw, sh), (0, 0, 0))
    d = ImageDraw.Draw(img)
    for _ in range(n):
        x = rng.uniform(-20, sw + 20)
        y = rng.uniform(-20, sh + 20)
        rx = rng.uniform(15, 75)
        ry = rng.uniform(10, 48)
        c = palette[int(rng.integers(len(palette)))]
        d.ellipse([x - rx, y - ry, x + rx, y + ry], fill=c)
    img = img.filter(ImageFilter.GaussianBlur(max(1, blur // scale)))
    return img.resize((w, h), Image.BICUBIC)


def add_stars(img, rng, n, y_max=None, bright=255):
    d = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    for _ in range(n):
        x = rng.uniform(0, w)
        y = rng.uniform(0, h if y_max is None else y_max)
        r = rng.uniform(0.7, 2.4)
        b = int(rng.uniform(140, bright))
        tint = [(255, 255, 255), (205, 232, 255),
                (255, 222, 240), (255, 244, 214)][int(rng.integers(4))]
        d.ellipse([x - r, y - r, x + r, y + r], fill=tint + (b,))
        if r > 1.8:
            d.line([x - r * 3, y, x + r * 3, y], fill=tint + (b // 2,), width=1)
            d.line([x, y - r * 3, x, y + r * 3], fill=tint + (b // 2,), width=1)
    return img


def glow_sprite(size, color):
    """Radial-gradient glow, RGBA, transparent at the edge."""
    s = int(size)
    yy, xx = np.mgrid[0:s, 0:s]
    cx = cy = s / 2.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (s / 2.0)
    dist = np.clip(dist, 0.0, 1.0)
    a = np.clip(1.0 - dist, 0.0, 1.0) ** 2.2
    arr = np.zeros((s, s, 4), dtype=np.uint8)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    arr[..., 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def scaled_alpha(sprite, factor):
    """Return a copy of an RGBA sprite with its alpha multiplied by factor."""
    r, g, b, a = sprite.split()
    a = a.point(lambda v: int(v * factor))
    out = Image.merge("RGBA", (r, g, b, a))
    return out


def ridge_poly(w, h, rng, base_y, amp, n=16, seed_jitter=0.0):
    pts = [(0, h)]
    xs = np.linspace(0, w, n)
    for x in xs:
        y = base_y + rng.uniform(-amp, amp)
        pts.append((float(x), float(y)))
    pts.append((w, h))
    return pts


def draw_ridge(img, rng, base_y, amp, fill, rim=None):
    d = ImageDraw.Draw(img, "RGBA")
    pts = ridge_poly(img.width, img.height, rng, base_y, amp)
    d.polygon(pts, fill=fill + (255,))
    if rim:
        top = pts[1:-1]
        d.line(top, fill=rim + (200,), width=3, joint="curve")
    return pts


def poly_vgrad(img, pts, c_top, c_bot):
    """Fill a polygon with a vertical gradient (top colour -> bottom colour)."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = int(min(xs)), int(max(xs)) + 1
    y0, y1 = int(min(ys)), int(max(ys)) + 1
    hh = max(1, y1 - y0)
    t = np.linspace(0.0, 1.0, hh)[:, None, None]
    ct = np.array(c_top, dtype=np.float32)
    cb = np.array(c_bot, dtype=np.float32)
    grad = (ct * (1 - t) + cb * t).astype(np.uint8)
    grad = np.repeat(grad, max(1, x1 - x0), axis=1)
    gimg = Image.fromarray(grad, "RGB").convert("RGBA")
    mask = Image.new("L", (x1 - x0, hh), 0)
    ImageDraw.Draw(mask).polygon([(x - x0, y - y0) for x, y in pts], fill=255)
    img.paste(gimg, (x0, y0), mask)


def make_twinks(rng, n, w=W, h=H, y_max=None):
    stars = []
    for _ in range(n):
        x = rng.uniform(0, w)
        y = rng.uniform(0, h if y_max is None else y_max)
        r = rng.uniform(1.0, 2.6)
        tint = [(255, 255, 255), (205, 232, 255),
                (255, 222, 240)][int(rng.integers(3))]
        stars.append((x, y, r, rng.uniform(0, 6.28), rng.uniform(0.3, 1.1), tint))
    return stars


def draw_twinks(frame, stars, t_abs):
    ov = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for (x, y, r, ph, f, tint) in stars:
        a = 0.30 + 0.70 * abs(math.sin(2 * math.pi * f * t_abs + ph))
        d.ellipse([x - r, y - r, x + r, y + r], fill=tint + (int(255 * a),))
    frame.alpha_composite(ov)


# ---------------------------------------------------------------- traveller
def traveller_sprite(scale=1.0):
    """Original hooded traveller, seen from behind. No face detail.
    Returns RGBA image; cloak dark indigo, cyan rim light, glowing sigil
    on the back, staff with a glowing orb."""
    S = int(430 * scale)
    Hh = int(1000 * scale)
    img = Image.new("RGBA", (S, Hh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = S / 2.0
    shoulder_y = 0.17 * Hh
    hem_y = 0.985 * Hh
    top_w = 0.155 * S
    bot_w = 0.40 * S
    # ground shadow
    d.ellipse([cx - bot_w * 0.9, hem_y - 0.012 * Hh,
               cx + bot_w * 0.9, hem_y + 0.012 * Hh], fill=(0, 0, 0, 110))
    # cloak body with a gently waving hem
    hem_pts = []
    for k in range(9):
        fx = -1.0 + 2.0 * k / 8.0
        hem_pts.append((cx + fx * bot_w, hem_y - 0.012 * Hh * abs(math.sin(fx * 3.1))))
    cloak = [(cx - top_w, shoulder_y), (cx + top_w, shoulder_y)]
    cloak += list(reversed(hem_pts))
    d.polygon(cloak, fill=(16, 10, 38, 255))
    # cloak fold shading (two darker inner panels)
    d.polygon([(cx - top_w * 0.45, shoulder_y + 0.02 * Hh),
               (cx + top_w * 0.1, shoulder_y + 0.02 * Hh),
               (cx + bot_w * 0.28, hem_y - 0.02 * Hh),
               (cx - bot_w * 0.12, hem_y - 0.02 * Hh)], fill=(10, 6, 26, 255))
    # rim light: cyan on the right edge, faint magenta on the left
    d.line([(cx + top_w, shoulder_y), (cx + bot_w, hem_y - 0.01 * Hh)],
           fill=(110, 235, 255, 235), width=max(2, int(3 * scale)))
    d.line([(cx - top_w, shoulder_y), (cx - bot_w, hem_y - 0.01 * Hh)],
           fill=(255, 110, 210, 130), width=max(2, int(2 * scale)))
    # hood: pointed cowl, dark, back of head only
    hood = [(cx - 0.145 * S, shoulder_y + 0.02 * Hh),
            (cx - 0.10 * S, 0.045 * Hh),
            (cx, 0.0),
            (cx + 0.10 * S, 0.045 * Hh),
            (cx + 0.145 * S, shoulder_y + 0.02 * Hh),
            (cx + 0.09 * S, shoulder_y + 0.06 * Hh),
            (cx - 0.09 * S, shoulder_y + 0.06 * Hh)]
    d.polygon(hood, fill=(20, 12, 46, 255))
    d.line([(cx + 0.10 * S, 0.045 * Hh), (cx + 0.145 * S, shoulder_y + 0.02 * Hh)],
           fill=(110, 235, 255, 200), width=max(2, int(2 * scale)))
    # glowing sigil on the back: 8-point star + circle, gold
    sx, sy = cx, 0.36 * Hh
    sr = 0.075 * S
    glow = glow_sprite(int(sr * 6), (255, 205, 110))
    img.alpha_composite(glow, (int(sx - glow.width / 2), int(sy - glow.height / 2)))
    d = ImageDraw.Draw(img)
    for k in range(8):
        ang = math.pi * k / 4.0
        x2 = sx + sr * math.cos(ang)
        y2 = sy + sr * math.sin(ang)
        d.line([sx, sy, x2, y2], fill=(255, 220, 140, 255),
               width=max(2, int(3 * scale)))
    d.ellipse([sx - sr * 0.45, sy - sr * 0.45, sx + sr * 0.45, sy + sr * 0.45],
              outline=(255, 230, 160, 255), width=max(2, int(3 * scale)))
    d.ellipse([sx - 3 * scale, sy - 3 * scale, sx + 3 * scale, sy + 3 * scale],
              fill=(255, 240, 190, 255))
    # staff, held to the right, with a glowing orb
    staff_x = cx + 0.33 * S
    d.line([staff_x, 0.06 * Hh, staff_x, 0.97 * Hh],
           fill=(38, 26, 66, 255), width=max(3, int(5 * scale)))
    d.line([staff_x, 0.06 * Hh, staff_x, 0.97 * Hh],
           fill=(150, 120, 220, 160), width=max(1, int(2 * scale)))
    orb_r = 0.055 * S
    og = glow_sprite(int(orb_r * 7), (120, 235, 255))
    img.alpha_composite(og, (int(staff_x - og.width / 2),
                             int(0.045 * Hh - og.height / 2)))
    d = ImageDraw.Draw(img)
    d.ellipse([staff_x - orb_r, 0.045 * Hh - orb_r,
               staff_x + orb_r, 0.045 * Hh + orb_r],
              fill=(190, 245, 255, 255), outline=(255, 255, 255, 255),
              width=max(1, int(2 * scale)))
    return img


def draw_title(img, text, y, size=96, spacing=26,
               color=(246, 240, 255, 255), glow=(168, 92, 255)):
    """Letter-spaced title with a soft neon glow, drawn onto an RGBA image."""
    font = ImageFont.truetype(FONT_BOLD, size)
    widths = [ImageDraw.Draw(img).textlength(ch, font=font) for ch in text]
    total = sum(widths) + spacing * (len(text) - 1)
    x = (img.width - total) / 2.0
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for ch, wd in zip(text, widths):
        d.text((x, y), ch, font=font, fill=color)
        x += wd + spacing
    glow_layer = ov.filter(ImageFilter.GaussianBlur(16))
    img.alpha_composite(glow_layer)
    img.alpha_composite(glow_layer)
    img.alpha_composite(ov)
    return img


# ---------------------------------------------------------------- shots
# Each builder returns a dict:
#   base: RGBA image OW x OH (static background)
#   zoom: (k_start, k_end)  crop-size factor, 1.0667 = full overscan
#   pan:  ((fx0, fy0), (fx1, fy1))  crop-origin fractions 0..1
#   dyn:  fn(frame, t01, t_abs, m)  per-frame drawing, m maps base->frame
#   twinks: precomputed twinkling-star list (frame space)

def shot0_traveller(rng):
    """Shot 1 — the opening: hooded traveller on a ridge under a violet
    nebula sky. Title ASTRAL AGE."""
    sky = vgrad(OW, OH, [(0.0, (14, 4, 42)), (0.45, (42, 14, 78)),
                         (0.75, (74, 26, 106)), (1.0, (30, 10, 54))])
    neb = nebula(OW, OH, rng, [(120, 40, 160), (40, 130, 150),
                                (190, 60, 140), (70, 60, 170)], n=34)
    base = screen_blend(sky, neb).convert("RGBA")
    add_stars(base, rng, 260)
    draw_ridge(base, rng, 0.88 * OH, 46, (12, 6, 30), rim=(90, 200, 220))
    draw_ridge(base, rng, 0.95 * OH, 30, (8, 4, 20))
    trav = traveller_sprite(1.0)
    tx = int(OW / 2 - trav.width / 2)
    ty = int(0.88 * OH - trav.height + 60)
    base.alpha_composite(trav, (tx, ty))
    draw_title(base, "ASTRAL AGE", int(0.16 * OH), size=92)
    sigil_base = (OW / 2, ty + 0.36 * trav.height)
    tw = make_twinks(rng, 42, y_max=int(0.7 * H))

    def dyn(frame, t01, t_abs, m):
        draw_twinks(frame, tw, t_abs)
        pulse = 0.55 + 0.45 * math.sin(2 * math.pi * 0.55 * t_abs)
        gx, gy = m(*sigil_base)
        g = glow_sprite(260, (255, 205, 110))
        frame.alpha_composite(scaled_alpha(g, 0.35 + 0.45 * pulse),
                              (int(gx - 130), int(gy - 130)))
        # staff orb shimmer
        ox, oy = m(OW / 2 + 0.33 * trav.width * 0.5 + 0.33 * trav.width * 0.5,
                   ty + 0.045 * trav.height)
        og = glow_sprite(150, (120, 235, 255))
        frame.alpha_composite(scaled_alpha(og, 0.4 + 0.4 * pulse),
                              (int(ox - 75), int(oy - 75)))

    return {"base": base, "zoom": (1.0667, 1.0),
            "pan": ((0.5, 0.5), (0.5, 0.42)),
            "dyn": dyn, "twinks": tw}


def _planet_sprite(rng):
    """Chrome-ringed planet, RGBA 560x560, drawn once."""
    S = 560
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    # ring (drawn first, tilted)
    ring = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(ring)
    d.ellipse([20, 200, 540, 360], outline=(190, 225, 255, 220), width=10)
    d.ellipse([34, 212, 526, 348], outline=(255, 150, 220, 140), width=4)
    ring = ring.rotate(-16, resample=Image.BICUBIC, center=(S / 2, S / 2))
    img.alpha_composite(ring)
    # disc: vertical gradient clipped to a circle
    disc = vgrad(S, S, [(0.0, (150, 90, 200)), (0.5, (90, 60, 160)),
                        (1.0, (40, 20, 90))])
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).ellipse([110, 110, 450, 450], fill=255)
    img.paste(disc, (0, 0), mask)
    d = ImageDraw.Draw(img)
    # terminator shadow + highlight crescent
    d.ellipse([110, 110, 450, 450], outline=(230, 240, 255, 90), width=3)
    d.ellipse([150, 140, 330, 320], fill=(255, 240, 255, 46))
    d.ellipse([300, 300, 430, 430], fill=(10, 8, 40, 70))
    return img


def shot1_nebula_sea(rng):
    """Shot 2 — nebula sea with a chrome-ringed planet drifting."""
    sky = vgrad(OW, OH, [(0.0, (10, 6, 44)), (0.5, (30, 20, 84)),
                         (1.0, (58, 22, 96))])
    neb = nebula(OW, OH, rng, [(30, 150, 160), (180, 50, 150),
                                (90, 60, 180), (40, 110, 130)], n=40)
    base = screen_blend(sky, neb).convert("RGBA")
    add_stars(base, rng, 320)
    planet = _planet_sprite(rng)
    tw = make_twinks(rng, 46)

    def dyn(frame, t01, t_abs, m):
        draw_twinks(frame, tw, t_abs)
        # planet drifts slowly right and slightly down
        px = int(90 + t01 * 130)
        py = int(430 + t01 * 60)
        frame.alpha_composite(planet, (px, py))
        # soft glow behind the planet
        g = glow_sprite(700, (120, 90, 220))
        frame.alpha_composite(scaled_alpha(g, 0.30),
                              (px + 280 - 350, py + 280 - 350))

    return {"base": base, "zoom": (1.0667, 1.02),
            "pan": ((0.5, 0.5), (0.62, 0.5)),
            "dyn": dyn, "twinks": tw}


def _octahedron(frame, cx, cy, s, turn, c_left, c_right, edge=(240, 250, 255, 220)):
    """Chrome octahedron (diamond) with two gradient faces."""
    wl = s * (0.52 + 0.16 * math.sin(turn))
    wr = s * (0.52 - 0.16 * math.sin(turn))
    top = (cx, cy - s * 0.62)
    bot = (cx, cy + s * 0.62)
    left = (cx - wl, cy)
    right = (cx + wr, cy)
    poly_vgrad(frame, [top, left, bot], c_left[0], c_left[1])
    poly_vgrad(frame, [top, right, bot], c_right[0], c_right[1])
    d = ImageDraw.Draw(frame, "RGBA")
    d.line([top, left, bot, right, top], fill=edge, width=3, joint="curve")
    d.line([left, right], fill=(255, 255, 255, 120), width=2)
    # facet highlight
    d.line([top, (cx, cy)], fill=(255, 255, 255, 160), width=2)


def shot2_chrome(rng):
    """Shot 3 — chrome geometry: a great turning octahedron, small
    floaters, indigo sky."""
    sky = vgrad(OW, OH, [(0.0, (12, 8, 52)), (0.55, (38, 24, 96)),
                         (1.0, (20, 12, 60))])
    neb = nebula(OW, OH, rng, [(60, 90, 190), (150, 60, 160)], n=22)
    base = screen_blend(sky, neb).convert("RGBA")
    add_stars(base, rng, 240)
    g = glow_sprite(900, (90, 140, 230))
    base.alpha_composite(g, (int(OW / 2 - 450), int(0.42 * OH - 450)))
    draw_ridge(base, rng, 0.94 * OH, 34, (10, 6, 28), rim=(120, 180, 230))
    tw = make_twinks(rng, 36, y_max=int(0.75 * H))
    floaters = [(rng.uniform(0.12, 0.88) * W, rng.uniform(0.15, 0.8) * H,
                 rng.uniform(28, 60), rng.uniform(0, 6.28)) for _ in range(5)]

    def dyn(frame, t01, t_abs, m):
        draw_twinks(frame, tw, t_abs)
        turn = 2 * math.pi * 0.12 * t_abs
        _octahedron(frame, W / 2, int(0.42 * H), 300, turn,
                    ((200, 230, 255), (70, 90, 170)),
                    ((255, 170, 230), (120, 50, 140)))
        for (fx, fy, fs, ph) in floaters:
            bob = 14 * math.sin(2 * math.pi * 0.4 * t_abs + ph)
            _octahedron(frame, fx, fy + bob, fs, turn * 1.7 + ph,
                        ((170, 210, 255), (60, 80, 150)),
                        ((255, 200, 240), (110, 50, 130)))

    return {"base": base, "zoom": (1.0667, 1.0),
            "pan": ((0.5, 0.5), (0.5, 0.46)),
            "dyn": dyn, "twinks": tw}


def _crystal(frame, x, base_y, w, h, c_top, c_bot, rim=(255, 255, 255, 170)):
    pts = [(x, base_y - h),
           (x + w * 0.34, base_y - h * 0.70),
           (x + w * 0.5, base_y - h * 0.52),
           (x + w * 0.5, base_y),
           (x - w * 0.5, base_y),
           (x - w * 0.5, base_y - h * 0.52),
           (x - w * 0.34, base_y - h * 0.70)]
    poly_vgrad(frame, pts, c_top, c_bot)
    d = ImageDraw.Draw(frame, "RGBA")
    d.line([(x, base_y - h), (x + w * 0.34, base_y - h * 0.70),
            (x + w * 0.5, base_y - h * 0.52)], fill=rim, width=2)
    d.line([(x, base_y - h), (x, base_y)], fill=(255, 255, 255, 70), width=1)


def shot3_crystals(rng):
    """Shot 4 — crystal field: glowing teal/magenta/amber crystals."""
    sky = vgrad(OW, OH, [(0.0, (16, 6, 48)), (0.5, (56, 20, 96)),
                         (0.8, (96, 34, 110)), (1.0, (26, 10, 44))])
    neb = nebula(OW, OH, rng, [(140, 50, 150), (40, 140, 150)], n=26)
    base = screen_blend(sky, neb).convert("RGBA")
    add_stars(base, rng, 260, y_max=int(0.6 * OH))
    draw_ridge(base, rng, 0.9 * OH, 40, (14, 8, 34), rim=(200, 120, 200))
    # ground glow
    g = glow_sprite(1000, (120, 60, 180))
    base.alpha_composite(g, (int(OW / 2 - 500), int(0.86 * OH - 500)))
    # crystals on the base (static), tips recorded for the shimmer
    palette = [((150, 250, 255), (20, 90, 130)),
               ((255, 140, 225), (110, 30, 110)),
               ((255, 205, 130), (130, 80, 30))]
    tips = []
    xs = sorted(rng.uniform(0.04, 0.96, 11) * OW)
    for i, x in enumerate(xs):
        hgt = rng.uniform(180, 520) * (0.55 + 0.45 * math.sin(i * 1.3 + 0.7) ** 2 + 0.3)
        wd = rng.uniform(90, 170)
        c_top, c_bot = palette[i % len(palette)]
        _crystal(base, float(x), 0.97 * OH, wd, float(hgt), c_top, c_bot)
        tips.append((float(x), 0.97 * OH - float(hgt), c_top))
    tw = make_twinks(rng, 34, y_max=int(0.6 * H))

    def dyn(frame, t01, t_abs, m):
        draw_twinks(frame, tw, t_abs)
        for (bx, by, c) in tips:
            fx, fy = m(bx, by)
            pulse = 0.5 + 0.5 * math.sin(2 * math.pi * 0.7 * t_abs + bx * 0.01)
            gg = glow_sprite(170, c)
            frame.alpha_composite(scaled_alpha(gg, 0.25 + 0.5 * pulse),
                                  (int(fx - 85), int(fy - 85)))

    return {"base": base, "zoom": (1.0667, 1.0),
            "pan": ((0.5, 0.5), (0.5, 0.44)),
            "dyn": dyn, "twinks": tw}


def shot4_gate(rng):
    """Shot 5 — the star gate: a huge glowing portal ring, the traveller
    small, walking toward it."""
    sky = vgrad(OW, OH, [(0.0, (8, 4, 30)), (0.5, (26, 10, 62)),
                         (1.0, (12, 6, 34))])
    neb = nebula(OW, OH, rng, [(120, 50, 170), (40, 120, 150)], n=20)
    base = screen_blend(sky, neb).convert("RGBA")
    add_stars(base, rng, 300)
    draw_ridge(base, rng, 0.93 * OH, 36, (8, 4, 22), rim=(90, 200, 220))
    trav = traveller_sprite(0.42)
    tx = int(OW / 2 - trav.width / 2)
    ty = int(0.93 * OH - trav.height + 26)
    base.alpha_composite(trav, (tx, ty))
    tw = make_twinks(rng, 40)
    cx, cy, R = W // 2, int(0.40 * H), 330

    def dyn(frame, t01, t_abs, m):
        draw_twinks(frame, tw, t_abs)
        pulse = 0.5 + 0.5 * math.sin(2 * math.pi * 0.5 * t_abs)
        # halo
        g = glow_sprite(1000, (150, 80, 255))
        frame.alpha_composite(scaled_alpha(g, 0.30 + 0.25 * pulse),
                              (cx - 500, cy - 500))
        g2 = glow_sprite(760, (80, 220, 255))
        frame.alpha_composite(scaled_alpha(g2, 0.25 + 0.25 * pulse),
                              (cx - 380, cy - 380))
        # interior: dark disc with rotating arcs
        d = ImageDraw.Draw(frame, "RGBA")
        d.ellipse([cx - R * 0.82, cy - R * 0.82, cx + R * 0.82, cy + R * 0.82],
                  fill=(8, 4, 30, 255))
        for k in range(5):
            a0 = (t_abs * 40 + k * 72) % 360
            rr = R * (0.25 + 0.13 * k)
            col = [(120, 235, 255, 220), (255, 120, 220, 200),
                   (255, 220, 140, 190)][k % 3]
            d.arc([cx - rr, cy - rr, cx + rr, cy + rr], a0, a0 + 150,
                  fill=col, width=5)
        # rings
        d.ellipse([cx - R, cy - R, cx + R, cy + R],
                  outline=(200, 245, 255, 255), width=12)
        d.ellipse([cx - R - 26, cy - R - 26, cx + R + 26, cy + R + 26],
                  outline=(255, 110, 215, 200), width=5)
        # light rays fanning out
        for k in range(7):
            ang = math.pi * (-0.85 + 0.28 * k)
            x2 = cx + 700 * math.cos(ang)
            y2 = cy + 700 * math.sin(ang)
            d.polygon([(cx, cy), (x2 - 26, y2), (x2 + 26, y2)],
                      fill=(180, 140, 255, 26))

    return {"base": base, "zoom": (1.0667, 1.0),
            "pan": ((0.5, 0.5), (0.5, 0.44)),
            "dyn": dyn, "twinks": tw}


def shot5_tunnel(rng):
    """Shot 6 — through the gate: a tunnel of expanding light rings."""
    base = Image.new("RGBA", (OW, OH), (6, 3, 22, 255))
    neb = nebula(OW, OH, rng, [(64, 42, 128), (32, 64, 116)], n=18)
    base = screen_blend(base.convert("RGB"), neb).convert("RGBA")
    add_stars(base, rng, 260)
    tw = make_twinks(rng, 30)
    cx, cy = W // 2, int(0.44 * H)

    def dyn(frame, t01, t_abs, m):
        pulse = 0.5 + 0.5 * math.sin(2 * math.pi * 0.8 * t_abs)
        g = glow_sprite(1300, (150, 100, 255))
        frame.alpha_composite(scaled_alpha(g, 0.5 + 0.3 * pulse),
                              (cx - 650, cy - 650))
        d = ImageDraw.Draw(frame, "RGBA")
        # bright core at the far end of the tunnel
        d.ellipse([cx - 95, cy - 95, cx + 95, cy + 95],
                  fill=(235, 225, 255, 255))
        d.ellipse([cx - 55, cy - 55, cx + 55, cy + 55],
                  fill=(255, 255, 255, 255))
        # expanding rings, rushing toward the viewer
        for k in range(8):
            p = ((k / 8.0) + t01 * 0.85) % 1.0
            rr = 60 + (p ** 2.2) * 1050
            alpha = int(255 * (1 - p) ** 1.2)
            col = [(130, 235, 255, alpha), (255, 120, 220, alpha),
                   (255, 220, 150, alpha)][k % 3]
            wd = max(3, int(16 * (1 - p) + 3))
            d.ellipse([cx - rr, cy - rr * 1.05, cx + rr, cy + rr * 1.05],
                      outline=col, width=wd)
        # streaking stars: short radial lines
        for k in range(40):
            ang = (k * 2.39996) % (2 * math.pi)
            r0 = 130 + (k * 41) % 520
            r1 = r0 + 120 + (k % 5) * 30
            x0 = cx + r0 * math.cos(ang)
            y0 = cy + r0 * math.sin(ang) * 1.05
            x1 = cx + r1 * math.cos(ang)
            y1 = cy + r1 * math.sin(ang) * 1.05
            d.line([x0, y0, x1, y1], fill=(220, 235, 255, 170), width=3)
        draw_twinks(frame, tw, t_abs)

    return {"base": base, "zoom": (1.0, 1.0),
            "pan": ((0.5, 0.5), (0.5, 0.5)),
            "dyn": dyn, "twinks": tw}


def shot6_dawn(rng):
    """Shot 7 — dawn: amber sun rising over a crystal ridge."""
    sky = vgrad(OW, OH, [(0.0, (30, 12, 64)), (0.35, (96, 38, 96)),
                         (0.62, (214, 96, 96)), (0.8, (255, 176, 96)),
                         (1.0, (120, 60, 60))])
    neb = nebula(OW, OH, rng, [(200, 110, 130), (120, 70, 160)], n=14)
    base = screen_blend(sky, neb).convert("RGBA")
    add_stars(base, rng, 120, y_max=int(0.35 * OH))
    draw_ridge(base, rng, 0.92 * OH, 44, (24, 10, 40), rim=(255, 180, 120))
    # silhouetted crystals on the ridge
    for x in sorted(rng.uniform(0.05, 0.95, 7) * OW):
        hgt = rng.uniform(140, 380)
        _crystal(base, float(x), 0.94 * OH, rng.uniform(80, 140),
                 float(hgt), (90, 40, 80), (30, 12, 40))
    tw = make_twinks(rng, 18, y_max=int(0.3 * H))

    def dyn(frame, t01, t_abs, m):
        draw_twinks(frame, tw, t_abs)
        # sun rises slowly: y from 0.62H to 0.50H
        sy = int(H * (0.62 - 0.12 * t01))
        sx = W // 2
        g = glow_sprite(1100, (255, 170, 90))
        frame.alpha_composite(scaled_alpha(g, 0.55), (sx - 550, sy - 550))
        g2 = glow_sprite(560, (255, 220, 150))
        frame.alpha_composite(scaled_alpha(g2, 0.7), (sx - 280, sy - 280))
        d = ImageDraw.Draw(frame, "RGBA")
        d.ellipse([sx - 130, sy - 130, sx + 130, sy + 130],
                  fill=(255, 240, 200, 255))
        d.ellipse([sx - 130, sy - 130, sx + 130, sy + 130],
                  outline=(255, 255, 255, 220), width=4)
        # light rays
        for k in range(9):
            ang = math.pi * (-0.95 + 0.24 * k)
            x2 = sx + 900 * math.cos(ang)
            y2 = sy + 900 * math.sin(ang)
            d.polygon([(sx, sy), (x2 - 30, y2), (x2 + 30, y2)],
                      fill=(255, 200, 130, 30))

    return {"base": base, "zoom": (1.0667, 1.01),
            "pan": ((0.5, 0.5), (0.5, 0.46)),
            "dyn": dyn, "twinks": tw}


def shot7_homecoming(rng):
    """Shot 8 — homecoming: the traveller back on the ridge at dawn,
    sigil glowing, sun behind."""
    sky = vgrad(OW, OH, [(0.0, (26, 10, 58)), (0.35, (88, 34, 92)),
                         (0.6, (200, 88, 96)), (0.8, (255, 178, 100)),
                         (1.0, (110, 56, 58))])
    neb = nebula(OW, OH, rng, [(190, 100, 130), (110, 70, 160)], n=14)
    base = screen_blend(sky, neb).convert("RGBA")
    add_stars(base, rng, 140, y_max=int(0.35 * OH))
    draw_ridge(base, rng, 0.88 * OH, 46, (20, 8, 36), rim=(255, 180, 120))
    draw_ridge(base, rng, 0.95 * OH, 30, (14, 6, 26))
    for x in [0.08 * OW, 0.90 * OW]:
        _crystal(base, float(x), 0.94 * OH, 120, 300,
                 (255, 190, 140), (90, 40, 60))
    trav = traveller_sprite(1.05)
    tx = int(OW / 2 - trav.width / 2)
    ty = int(0.88 * OH - trav.height + 60)
    base.alpha_composite(trav, (tx, ty))
    sigil_base = (OW / 2, ty + 0.36 * trav.height)
    tw = make_twinks(rng, 26, y_max=int(0.5 * H))

    def dyn(frame, t01, t_abs, m):
        draw_twinks(frame, tw, t_abs)
        # dawn glow behind the traveller
        gx, gy = m(OW / 2, ty + 0.30 * trav.height)
        pulse = 0.5 + 0.5 * math.sin(2 * math.pi * 0.45 * t_abs)
        g = glow_sprite(900, (255, 180, 100))
        frame.alpha_composite(scaled_alpha(g, 0.40 + 0.2 * pulse),
                              (int(gx - 450), int(gy - 450)))
        # sigil pulse
        sx, sy = m(*sigil_base)
        sg = glow_sprite(260, (255, 205, 110))
        frame.alpha_composite(scaled_alpha(sg, 0.35 + 0.45 * pulse),
                              (int(sx - 130), int(sy - 130)))

    return {"base": base, "zoom": (1.05, 1.0),
            "pan": ((0.5, 0.5), (0.5, 0.5)),
            "dyn": dyn, "twinks": tw}


SHOT_BUILDERS = [shot0_traveller, shot1_nebula_sea, shot2_chrome,
                 shot3_crystals, shot4_gate, shot5_tunnel,
                 shot6_dawn, shot7_homecoming]


# ---------------------------------------------------------------- audio
CHORDS = [
    [110.00, 130.81, 164.81, 246.94, 329.63],   # Am9
    [87.31, 110.00, 130.81, 164.81, 196.00],   # Fmaj7
    [130.81, 164.81, 196.00, 246.94, 293.66],  # Cmaj7
    [98.00, 123.47, 146.83, 164.81, 220.00],   # G add9
]
CHORD_LEN = DUR / len(CHORDS)                  # 11.25 s per chord
XFADE = 2.5                                    # overlap between chords


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def synth_audio(path):
    """Slow ambient synth pads: detuned sine stacks per chord, crossfaded,
    with a gentle low-frequency swell. Stereo 16-bit WAV."""
    total = int(SR * DUR)
    out = np.zeros((total, 2), dtype=np.float64)
    for ci, freqs in enumerate(CHORDS):
        seg = CHORD_LEN + (XFADE if ci < len(CHORDS) - 1 else 0.0)
        n = int(SR * seg)
        t = np.arange(n, dtype=np.float64) / SR
        env = smoothstep(t / 3.0)
        if ci < len(CHORDS) - 1:
            env *= 1.0 - smoothstep((t - (seg - XFADE)) / XFADE)
        else:
            env *= 1.0 - smoothstep((t - (seg - 2.0)) / 2.0)
        lfo = 0.90 + 0.10 * np.sin(2 * math.pi * 0.07 * t + ci * 1.3)
        buf = np.zeros((n, 2), dtype=np.float64)
        for fi, f in enumerate(freqs):
            amp = 0.16 if fi < 3 else 0.10
            # left / right use slightly different detunes -> wide stereo
            for ch, det in enumerate((1.002, 1.003)):
                buf[:, ch] += amp * np.sin(2 * math.pi * f * det * t)
                buf[:, ch] += amp * 0.35 * np.sin(2 * math.pi * f / det * t)
            buf[:, 0] += amp * 0.22 * np.sin(2 * math.pi * 2 * f * t)
            buf[:, 1] += amp * 0.22 * np.sin(2 * math.pi * 2 * f * 1.001 * t)
        # faint high shimmer, tremolo
        shimmer = 0.018 * np.sin(2 * math.pi * 1318.5 * t) \
            * (0.6 + 0.4 * np.sin(2 * math.pi * 0.5 * t))
        buf[:, 0] += shimmer
        buf[:, 1] += shimmer * 0.9
        buf *= (env * lfo)[:, None]
        start = int(ci * CHORD_LEN * SR)
        end = min(total, start + n)
        out[start:end] += buf[:end - start]
    # global fades
    fade_in = smoothstep(np.arange(total) / SR / 0.8)
    fade_out = 1.0 - smoothstep((np.arange(total) / SR - (DUR - 1.5)) / 1.5)
    out *= (fade_in * fade_out)[:, None]
    peak = np.max(np.abs(out))
    out = (out / peak * 0.62 * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(out.tobytes())
    return peak


# ---------------------------------------------------------------- render
def crop_frame(base, t01, zoom, pan):
    k = zoom[0] + (zoom[1] - zoom[0]) * t01
    cw, ch = W * k, H * k
    fx0 = (OW - cw) * (pan[0][0] + (pan[1][0] - pan[0][0]) * t01)
    fy0 = (OH - ch) * (pan[0][1] + (pan[1][1] - pan[0][1]) * t01)
    crop = base.crop((int(fx0), int(fy0), int(fx0 + cw), int(fy0 + ch)))
    frame = crop.resize((W, H), Image.BICUBIC).convert("RGBA")

    def m(bx, by):
        return ((bx - fx0) * W / cw, (by - fy0) * H / ch)

    return frame, m


def build_shots():
    shots = []
    for i, builder in enumerate(SHOT_BUILDERS):
        rng = np.random.default_rng(20261209 + 17 * i)
        shots.append(builder(rng))
        print(f"  shot {i + 1}/8 base built", flush=True)
    return shots


def render_video(shots):
    audio_path = os.path.join(HERE, "audio.wav")
    video_path = os.path.join(HERE, "video.mp4")
    print("synthesising audio ...", flush=True)
    synth_audio(audio_path)
    cmd = ["ffmpeg", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", audio_path,
           "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "19", "-preset", "medium",
           "-c:a", "aac", "-b:a", "128k",
           "-movflags", "+faststart",
           "-shortest", video_path]
    err_f = open(os.path.join(HERE, "ffmpeg.log"), "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=err_f)
    frame_no = 0
    for si, shot in enumerate(shots):
        for fi in range(FPSHOT):
            t01 = fi / FPSHOT
            t_abs = si * SHOT + fi / FPS
            frame, m = crop_frame(shot["base"], t01, shot["zoom"], shot["pan"])
            shot["dyn"](frame, t01, t_abs, m)
            proc.stdin.write(frame.convert("RGB").tobytes())
            frame_no += 1
            if frame_no % 120 == 0:
                print(f"  frame {frame_no}/{TOTAL}", flush=True)
    proc.stdin.close()
    rc = proc.wait()
    err_f.close()
    if rc != 0:
        with open(os.path.join(HERE, "ffmpeg.log"), encoding="utf-8",
                  errors="replace") as f:
            sys.stderr.write(f.read())
        raise SystemExit(f"ffmpeg failed (rc={rc})")
    print(f"wrote {video_path} ({frame_no} frames)", flush=True)
    return video_path


def make_keyframes(video_path):
    """Sheet of 8 stills with EXACTLY the commands from RULES.txt."""
    script = r'''
D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 video.mp4)
for i in 0 1 2 3 4 5 6 7; do
  T=$(awk -v i=$i -v d="$D" 'BEGIN { printf "%.3f", (i + 0.5) * d / 8 }')
  ffmpeg -v error -y -ss "$T" -i video.mp4 -frames:v 1 \
    -vf "scale=248:441:force_original_aspect_ratio=decrease,pad=248:441:(ow-iw)/2:(oh-ih)/2:black" still-$i.png
done
ffmpeg -v error -y -i still-%d.png -vf "tile=4x2:padding=4:color=black" -frames:v 1 -q:v 3 keyframes.jpg
'''
    r = subprocess.run(["bash", "-c", script], cwd=HERE,
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr)
        raise SystemExit("keyframes commands failed")
    # clean up the intermediate stills (they must not ship in the repo)
    for i in range(8):
        p = os.path.join(HERE, f"still-{i}.png")
        if os.path.exists(p):
            os.remove(p)


def verify():
    import json
    video_path = os.path.join(HERE, "video.mp4")
    kf_path = os.path.join(HERE, "keyframes.jpg")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams",
         "-of", "json", video_path], capture_output=True, text=True)
    info = json.loads(probe.stdout)
    dur = float(info["format"]["duration"])
    size = int(info["format"]["size"])
    vstream = next(s for s in info["streams"] if s["codec_type"] == "video")
    astream = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    kf = Image.open(kf_path)
    print("== VERIFICATION ==")
    print(f"duration: {dur:.3f}s (want 30-90)")
    print(f"video codec: {vstream['codec_name']} {vstream['width']}x{vstream['height']}")
    print(f"audio stream: {'yes ' + astream['codec_name'] if astream else 'MISSING'}")
    print(f"file size: {size} bytes ({size / 1048576:.2f} MiB, limit 100)")
    print(f"keyframes.jpg: {kf.size[0]}x{kf.size[1]}, "
          f"{os.path.getsize(kf_path)} bytes (limit 1048576)")
    print("shot boundaries (s): " +
          ", ".join(f"{i * SHOT:.3f}" for i in range(N_SHOTS + 1)))
    print("sampling times (s): " +
          ", ".join(f"{(i + 0.5) * dur / 8:.3f}" for i in range(8)))
    ok = (30 <= dur <= 90 and vstream["codec_name"] == "h264"
          and vstream["width"] == 1080 and vstream["height"] == 1920
          and astream is not None and size <= 100 * 1048576
          and kf.size == (1004, 886)
          and os.path.getsize(kf_path) <= 1048576)
    print("ALL CHECKS PASS" if ok else "CHECKS FAILED — see above")
    return ok


def main():
    print("Astral Age Sprint — building 8 shots", flush=True)
    shots = build_shots()
    print("rendering + encoding video ...", flush=True)
    render_video(shots)
    print("making keyframes sheet (exact RULES.txt commands) ...", flush=True)
    make_keyframes(os.path.join(HERE, "video.mp4"))
    verify()


if __name__ == "__main__":
    main()
