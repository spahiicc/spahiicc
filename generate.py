#!/usr/bin/env python3
"""Generate profil.svg: a portrait drawn with 0s and 1s that rains into place,
next to a terminal that types out a short intro.

Usage:  python generate.py [path/to/photo.heic] [-o profil.svg]

The photo itself is never written anywhere; only the derived digit grid is.
"""

# ----------------------------------------------------------------- parameters
COLS = 96                 # digit columns across the portrait
COLOR = "#7dd3fc"         # single accent colour (ice blue)
BG = "#0d1117"            # GitHub dark background
SHADES = 7                # number of visible brightness levels
CONTRAST = 1.25           # global contrast boost after local equalisation
LOCAL_CONTRAST = 400      # unsharp-mask strength (percent) for local detail
GAMMA = 1.7               # <1 brightens mid-tones, >1 darkens them
BLACK_POINT = 0.26        # brightness below this is left empty
ASSEMBLE_SECONDS = 3.6    # time for the rain to settle into the face
FLICKER_FRACTION = 0.035  # share of digits that keep gently flickering
SEED = 7
SUNSET = False            # city skyline at sunset behind everything
SUN_X, SUN_Y, SUN_R = 905, 548, 58
HORIZON = 470             # where the sky glow peaks behind the skyline

# Crop, as fractions of the upright photo: head and shoulders.
CROP_LEFT, CROP_TOP, CROP_WIDTH = 0.13, 0.21, 0.815
# Soft head ellipse (in crop-relative coordinates) and shoulder line.
HEAD_CX, HEAD_CY, HEAD_RX, HEAD_RY = 0.54, 0.42, 0.28, 0.41
SHOULDER_Y = 0.64          # where the hoodie/shoulders begin
SHOULDER_SLOPE = 1.6       # how fast the shoulder region widens downwards

# Canvas layout
W, H = 1200, 600
FACE_X, FACE_Y, FACE_W, FACE_H = 24, 18, 528, 564
CHAR_ASPECT = 1.6         # glyph cell height / width for a monospace font
TERM_X, TERM_Y, TERM_W, TERM_H = 580, 96, 600, 420
TERM_FONT = 22
TERMINAL = [
    ("cmd", "whoami"),
    ("out", "Arslan Spahić"),
    ("cmd", "focus"),
    ("out", "IoT, AI and full-stack development"),
    ("cmd", "project"),
    ("out", "SmartGreenhouse"),
    ("cmd", "stack"),
    ("out", "C++ / Python / TypeScript / Java"),
    ("out", "ESP32 / Raspberry Pi / Next.js / Firebase"),
]
# ----------------------------------------------------------------------------

import argparse
import random
from collections import deque
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()
FONT = "ui-monospace,SFMono-Regular,Menlo,Consolas,'Liberation Mono','DejaVu Sans Mono',monospace"


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def mix(a, b, t):
    ra, rb = hex_rgb(a), hex_rgb(b)
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ra, rb))


def load(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = img.size
    rows_box = FACE_H / FACE_W  # crop aspect equals the on-canvas face box
    cw = int(w * CROP_WIDTH)
    ch = int(cw * rows_box)
    x0, y0 = int(w * CROP_LEFT), int(h * CROP_TOP)
    ch = min(ch, h - y0)
    return img.crop((x0, y0, x0 + cw, y0 + ch))


def background_mask(img, size=(320, 342)):
    """1 where the pixel is the bright, unsaturated wall connected to the border."""
    small = img.resize(size, Image.LANCZOS)
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32) / 255.0
    sat, val = hsv[..., 1], hsv[..., 2]
    wall = (val > 0.62) & (sat < 0.22)
    hgt, wid = wall.shape
    bg = np.zeros_like(wall)
    q = deque()
    for x in range(wid):
        for y in (0, hgt - 1):
            if wall[y, x]:
                q.append((y, x))
    for y in range(hgt):
        for x in (0, wid - 1):
            if wall[y, x]:
                q.append((y, x))
    while q:
        y, x = q.popleft()
        if bg[y, x] or not wall[y, x]:
            continue
        bg[y, x] = True
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < hgt and 0 <= nx < wid and not bg[ny, nx]:
                q.append((ny, nx))
    m = Image.fromarray((bg * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))
    return m.filter(ImageFilter.GaussianBlur(3))


def shape_mask(size):
    wid, hgt = size
    yy, xx = np.mgrid[0:hgt, 0:wid].astype(np.float32)
    u, v = xx / wid, yy / hgt
    head = ((u - HEAD_CX) / HEAD_RX) ** 2 + ((v - HEAD_CY) / HEAD_RY) ** 2
    head = np.clip((1.08 - head) * 5, 0, 1)              # soft edge
    half = 0.16 + np.clip(v - SHOULDER_Y, 0, None) * SHOULDER_SLOPE
    shoulders = np.clip((half - np.abs(u - HEAD_CX)) / 0.05, 0, 1)
    shoulders *= np.clip((v - SHOULDER_Y + 0.06) / 0.08, 0, 1)
    return np.clip(np.maximum(head, shoulders), 0, 1)


def brightness_grid(img, cols, rows):
    gray = img.convert("L")
    gray = gray.filter(ImageFilter.UnsharpMask(radius=max(4, img.width // 60),
                                               percent=LOCAL_CONTRAST, threshold=2))
    work = (img.width // 3, img.height // 3)
    g = np.asarray(gray.resize(work, Image.LANCZOS), dtype=np.float32) / 255.0
    bg = np.asarray(background_mask(img, work).resize(work), dtype=np.float32) / 255.0
    fg = (1 - bg) * shape_mask(work)
    # equalise using only the subject's pixels, so the bright wall can't flatten the face
    inside = g[fg > 0.6]
    ranks = np.sort(inside)
    g = np.searchsorted(ranks, g).astype(np.float32) / len(ranks)
    g = np.clip((g - 0.5) * CONTRAST + 0.5, 0, 1) ** GAMMA
    g = g * np.clip(fg * 1.3, 0, 1)
    out = Image.fromarray((g * 255).astype(np.uint8)).resize((cols, rows), Image.BOX)
    return np.asarray(out, dtype=np.float32) / 255.0


def quantise(grid):
    levels = np.zeros(grid.shape, dtype=int)  # 0 = empty
    span = (grid - BLACK_POINT) / (1 - BLACK_POINT)
    vis = grid > BLACK_POINT
    levels[vis] = np.clip((span[vis] * SHADES).astype(int) + 1, 1, SHADES)
    return levels


def city_background(seed=SEED + 1):
    """Sunset sky, sun and a two-layer city skyline, drawn with plain shapes."""
    rnd = random.Random(seed)
    o = ['<defs>'
         '<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">'
         f'<stop offset="0" stop-color="{BG}"/>'
         '<stop offset=".38" stop-color="#141a33"/>'
         '<stop offset=".58" stop-color="#2b2150"/>'
         '<stop offset=".70" stop-color="#5a2a55"/>'
         '<stop offset=".78" stop-color="#a8424f"/>'
         '<stop offset=".84" stop-color="#e0703f"/>'
         '<stop offset=".90" stop-color="#f4a259"/>'
         '<stop offset="1" stop-color="#f8c27a"/>'
         '</linearGradient>'
         '<radialGradient id="sun" cx=".5" cy=".5" r=".5">'
         '<stop offset="0" stop-color="#fff1c9"/><stop offset=".55" stop-color="#ffd27f"/>'
         '<stop offset="1" stop-color="#ff9a4d"/></radialGradient>'
         '<radialGradient id="glow" cx=".5" cy=".5" r=".5">'
         '<stop offset="0" stop-color="#ffb366" stop-opacity=".55"/>'
         '<stop offset="1" stop-color="#ff7a45" stop-opacity="0"/></radialGradient>'
         '<linearGradient id="fade" x1="0" y1="0" x2="0" y2="1">'
         '<stop offset="0" stop-color="#05070c" stop-opacity="0"/>'
         '<stop offset="1" stop-color="#05070c" stop-opacity=".55"/></linearGradient>'
         '<radialGradient id="shade" cx=".5" cy=".5" r=".5">'
         f'<stop offset="0" stop-color="{BG}" stop-opacity=".85"/>'
         f'<stop offset=".7" stop-color="{BG}" stop-opacity=".6"/>'
         f'<stop offset="1" stop-color="{BG}" stop-opacity="0"/></radialGradient>'
         '</defs>',
         f'<rect width="{W}" height="{H}" fill="url(#sky)"/>']
    # a few faint stars in the dark upper sky
    for _ in range(46):
        x, y = rnd.uniform(0, W), rnd.uniform(4, H * 0.42)
        o.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{rnd.uniform(.5, 1.3):.1f}" '
                 f'fill="#e8f4ff" opacity="{rnd.uniform(.25, .7):.2f}"/>')
    o.append(f'<circle cx="{SUN_X}" cy="{SUN_Y}" r="{SUN_R * 3.4:.0f}" fill="url(#glow)"/>')
    o.append(f'<circle cx="{SUN_X}" cy="{SUN_Y}" r="{SUN_R}" fill="url(#sun)"/>')

    def skyline(base_h, var_h, color, win_color, win_p, min_w, max_w):
        x = -10.0
        while x < W:
            bw = rnd.uniform(min_w, max_w)
            bh = base_h + rnd.random() ** 1.6 * var_h
            top = H - bh
            o.append(f'<rect x="{x:.0f}" y="{top:.0f}" width="{bw + 1:.0f}" height="{bh:.0f}" fill="{color}"/>')
            r = rnd.random()
            if r < 0.18:      # antenna
                o.append(f'<rect x="{x + bw / 2 - 1:.0f}" y="{top - 22:.0f}" width="2" height="22" fill="{color}"/>')
            elif r < 0.30:    # stepped roof
                o.append(f'<rect x="{x + bw * .2:.0f}" y="{top - 12:.0f}" width="{bw * .6:.0f}" height="13" fill="{color}"/>')
            if win_color:
                for wy in range(int(top) + 8, H - 6, 11):
                    for wx in range(int(x) + 5, int(x + bw) - 6, 8):
                        if rnd.random() < win_p:
                            o.append(f'<rect x="{wx}" y="{wy}" width="3" height="5" fill="{win_color}" '
                                     f'opacity="{rnd.uniform(.35, .9):.2f}"/>')
            x += bw + rnd.uniform(-2, 4)

    skyline(45, 105, "#3a2346", None, 0, 26, 64)                 # distant, hazy
    skyline(22, 85, "#0b0d16", "#ffc978", 0.16, 22, 58)        # near, with lit windows
    o.append(f'<rect y="{H * .55:.0f}" width="{W}" height="{H * .45:.0f}" fill="url(#fade)"/>')
    # soft shadow behind the portrait keeps the digits readable over the sky
    o.append(f'<ellipse cx="{FACE_X + FACE_W * .52:.0f}" cy="{FACE_Y + FACE_H * .55:.0f}" '
             f'rx="{FACE_W * .62:.0f}" ry="{FACE_H * .62:.0f}" fill="url(#shade)"/>')
    return "\n".join(o)


def build_svg(levels):
    rnd = random.Random(SEED)
    rows, cols = levels.shape
    cw = FACE_W / cols
    chh = FACE_H / rows
    fsize = round(min(chh * 1.05, cw / 0.52), 2)  # glyphs nearly fill the cell
    shade_fill = [None] + [mix(BG, COLOR, 0.16 + 0.84 * ((i - 1) / (SHADES - 1)) ** 1.25)
                           for i in range(1, SHADES + 1)]

    css = []
    body = []
    a = css.append

    a(f"text{{font-family:{FONT}}}")
    a(".f{text-anchor:middle;font-weight:700}")
    for i in range(1, SHADES + 1):
        a(f".s{i}{{fill:{shade_fill[i]}}}")
    # face columns fall into place
    a("@keyframes fall{0%{transform:translateY(var(--d));opacity:0}"
      "30%{opacity:.9}100%{transform:translateY(0);opacity:1}}")
    a(".c{animation:fall var(--t) cubic-bezier(.35,.05,.25,1) var(--w) both}")
    # flicker after settling
    a("@keyframes fl{0%,100%{opacity:1}50%{opacity:.35}}")
    for k in range(4):
        a(f".k{k}{{animation:fl {3.2 + k * 0.7:.1f}s ease-in-out "
          f"{ASSEMBLE_SECONDS + 0.4 + k * 0.9:.1f}s infinite}}")
    # passing rain streams
    a("@keyframes rain{0%{transform:translateY(-260px);opacity:0}"
      "15%{opacity:.55}85%{opacity:.35}100%{transform:translateY(760px);opacity:0}}")
    a(".r{opacity:0;animation:rain var(--t) linear var(--w) both}")

    # ---------------- portrait columns
    body.append(f'<g font-size="{fsize}">')
    for c in range(cols):
        x = round(FACE_X + (c + 0.5) * cw, 2)
        by_shade = {}
        flick = {}
        for r in range(rows):
            lv = levels[r, c]
            if not lv:
                continue
            ch = rnd.choice("01")
            y = round(FACE_Y + (r + 0.8) * chh, 1)
            if rnd.random() < FLICKER_FRACTION and lv >= 3:
                flick.setdefault((rnd.randrange(4), lv), []).append((y, ch))
            else:
                by_shade.setdefault(lv, []).append((y, ch))
        if not by_shade and not flick:
            continue
        dist = -(FACE_Y + FACE_H + rnd.uniform(40, 360))
        dur = rnd.uniform(1.5, 2.1)
        wait = rnd.uniform(0.0, ASSEMBLE_SECONDS - dur)
        body.append(f'<g class="c" style="--d:{dist:.0f}px;--t:{dur:.2f}s;--w:{wait:.2f}s">')
        for lv, cells in sorted(by_shade.items()):
            ys = " ".join(str(y) for y, _ in cells)
            txt = "".join(ch for _, ch in cells)
            xs = " ".join([str(x)] * len(cells))
            body.append(f'<text class="f s{lv}" x="{xs}" y="{ys}">{txt}</text>')
        for (k, lv), cells in sorted(flick.items()):
            ys = " ".join(str(y) for y, _ in cells)
            txt = "".join(ch for _, ch in cells)
            xs = " ".join([str(x)] * len(cells))
            body.append(f'<text class="f s{lv} k{k}" x="{xs}" y="{ys}">{txt}</text>')
        body.append("</g>")
    body.append("</g>")

    # ---------------- rain streams over the portrait area
    body.append(f'<g font-size="{fsize}" class="rainlayer">')
    for _ in range(34):
        x = round(FACE_X + rnd.uniform(0, FACE_W), 1)
        n = rnd.randint(6, 14)
        ys = " ".join(str(round(i * chh, 1)) for i in range(n))
        txt = "".join(rnd.choice("01") for _ in range(n))
        dur = rnd.uniform(1.4, 2.4)
        wait = rnd.uniform(0, ASSEMBLE_SECONDS - 1.2)
        lv = rnd.randint(2, SHADES - 1)
        body.append(f'<text class="f s{lv} r" style="--t:{dur:.2f}s;--w:{wait:.2f}s" '
                    f'x="{" ".join([str(x)] * n)}" y="{ys}">{txt}</text>')
    body.append("</g>")

    # ---------------- terminal
    dim = mix(BG, COLOR, 0.28)
    panel = mix(BG, COLOR, 0.035)
    body.append(f'<rect x="{TERM_X}" y="{TERM_Y}" width="{TERM_W}" height="{TERM_H}" rx="10" '
                f'fill="{panel}" stroke="{dim}" stroke-width="1"/>')
    body.append(f'<line x1="{TERM_X}" y1="{TERM_Y + 34}" x2="{TERM_X + TERM_W}" '
                f'y2="{TERM_Y + 34}" stroke="{dim}" stroke-width="1"/>')
    for i in range(3):
        body.append(f'<circle cx="{TERM_X + 20 + i * 18}" cy="{TERM_Y + 17}" r="5" '
                    f'fill="{mix(BG, COLOR, 0.18 + i * 0.12)}"/>')
    body.append(f'<text x="{TERM_X + TERM_W / 2}" y="{TERM_Y + 22}" font-size="13" '
                f'text-anchor="middle" fill="{mix(BG, COLOR, 0.55)}">spahiicc — zsh</text>')

    cwt = TERM_FONT * 0.6
    lh = TERM_FONT * 1.6
    tx = TERM_X + 24
    ty = TERM_Y + 34 + 22 + TERM_FONT
    t = 0.9
    a("@keyframes show{from{opacity:0}to{opacity:1}}")
    for i, (kind, line) in enumerate(TERMINAL):
        y = ty + i * lh
        if kind == "cmd":
            body.append(f'<text x="{tx}" y="{y}" font-size="{TERM_FONT}" fill="{mix(BG, COLOR, 0.55)}" '
                        f'class="ln" style="--w:{t:.2f}s">&gt;</text>')
            px = tx + cwt * 2
            body.append(f'<text x="{px}" y="{y}" font-size="{TERM_FONT}" fill="{COLOR}" '
                        f'font-weight="600" xml:space="preserve">{escape(line)}</text>')
            n = len(line)
            dur = 0.07 * n + 0.05
            # a background-coloured cover slides right one glyph at a time
            a(f"@keyframes ty{i}{{0%{{transform:translateX(0);animation-timing-function:steps({n},end)}}"
              f"95%{{transform:translateX({n * cwt:.1f}px)}}100%{{transform:translateX({TERM_W}px)}}}}")
            a(f"#cv{i}{{transform:translateX({TERM_W}px);animation:ty{i} {dur:.2f}s linear {t:.2f}s both}}")
            body.append(f'<rect id="cv{i}" x="{px - 1}" y="{y - TERM_FONT}" width="{TERM_W - (px - TERM_X) - 8}" '
                        f'height="{lh}" fill="{panel}"/>')
            t += dur + 0.35
        else:
            body.append(f'<text x="{tx}" y="{y}" font-size="{TERM_FONT}" fill="{mix(BG, COLOR, 0.8)}" '
                        f'class="ln" style="--w:{t:.2f}s" xml:space="preserve">{escape(line)}</text>')
            t += 0.3
        if kind == "out" and i + 1 < len(TERMINAL) and TERMINAL[i + 1][0] == "cmd":
            t += 0.25
    a(".ln{animation:show .25s ease-out var(--w) both}")
    yc = ty + len(TERMINAL) * lh
    body.append(f'<text x="{tx}" y="{yc}" font-size="{TERM_FONT}" fill="{mix(BG, COLOR, 0.55)}" '
                f'class="ln" style="--w:{t:.2f}s">&gt;</text>')
    a("@keyframes blink{0%,49%{opacity:1}50%,100%{opacity:0}}")
    a(f".cur{{animation:show .2s ease-out {t:.2f}s both,blink 1.1s step-end {t + 0.2:.2f}s infinite}}")
    body.append(f'<rect class="cur" x="{tx + cwt * 2}" y="{yc - TERM_FONT + 3}" width="{cwt}" '
                f'height="{TERM_FONT + 2}" fill="{COLOR}"/>')

    # reduced motion: finished, still portrait and full terminal
    a("@media (prefers-reduced-motion:reduce){*{animation:none!important}"
      ".rainlayer{display:none}}")

    alt = ("Arslan Spahić — portrait drawn in binary digits"
           + (" over a city skyline at sunset" if SUNSET else "")
           + ", next to a terminal introduction")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'role="img" aria-label="{escape(alt)}">\n<title>{escape(alt)}</title>\n'
            f'<style>{"".join(css)}</style>\n'
            f'<rect width="{W}" height="{H}" fill="{BG}"/>\n'
            + (city_background() + "\n" if SUNSET else "") + "\n".join(body) + "\n</svg>\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo", nargs="?", default="foto.heic")
    ap.add_argument("-o", "--out", default="profil.svg")
    args = ap.parse_args()
    img = load(args.photo)
    cw = FACE_W / COLS
    rows = round(FACE_H / (cw * CHAR_ASPECT))
    levels = quantise(brightness_grid(img, COLS, rows))
    svg = build_svg(levels)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"{args.out}: {COLS}x{rows} grid, {int((levels > 0).sum())} digits, "
          f"{len(svg.encode()) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
