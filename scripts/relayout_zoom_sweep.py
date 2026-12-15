#!/usr/bin/env python3
"""CPU-only: re-layout fig_zoom_sweep from existing PNG tiles (no GPU).

Fixes overprinted scale labels: one header row of scales; GT/VolSplat/Ours in a left margin.
Writes the appendix PNG, report-body PDF, and four README panels for Fig. 3.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
SRC_RAW = REPO / "reports/phase3/fig_zoom_sweep_4scene_raw.png"
SRC = REPO / "reports/phase3/fig_zoom_sweep_4scene.png"
OUT4 = REPO / "reports/phase3/fig_zoom_sweep_4scene.png"
OUT2_PNG = REPO / "reports/phase3/fig_zoom_sweep_2scene.png"
OUT2_PDF = REPO / "reports/phase3/fig_zoom_sweep_2scene.pdf"
OUT2_FIG = REPO / "reports/figures/fig_zoom_sweep_2scene.pdf"

# Layout used when the original GPU figure was written
TILE, PAD, LABEL_H, TITLE_H = 192, 4, 18, 22
SCALES = ["0.25x", "0.5x", "1x", "2x", "4x"]
METHODS = ["GT", "VolSplat", "Ours"]
SCENES = [
    ("5aca87f95a9412c6", "bedroom"),
    ("b4ccda687d2470b1", "stairs"),
    ("464d63c227f26d09", "bath"),
    ("e374bd9f7b295de5", "attic"),
]
BODY = {"b4ccda687d2470b1", "e374bd9f7b295de5"}
FIG3_DIR = REPO / "reports/figures/fig3"


def _font(size: int):
    for name in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        p = Path(name)
        if p.is_file():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def extract_tiles_from_old_layout(src: Image.Image) -> List[List[List[Image.Image]]]:
    """scenes × methods × scales from the original overprinted layout."""
    out = []
    for si in range(len(SCENES)):
        scene_tiles = []
        for mi in range(len(METHODS)):
            row = []
            r = si * 3 + mi
            for ci in range(len(SCALES)):
                x = PAD + ci * (TILE + PAD)
                y = TITLE_H + PAD + r * (TILE + LABEL_H + PAD) + LABEL_H
                row.append(src.crop((x, y, x + TILE, y + TILE)))
            scene_tiles.append(row)
        out.append(scene_tiles)
    return out


def compose(
    tiles: Sequence[Sequence[Sequence[Image.Image]]],
    scene_meta: Sequence[Tuple[str, str]],
    title: str,
) -> Image.Image:
    # Scale labels once in header. Left margin = method names only.
    # Scene id sits on its own banner row above each 3-method block (not on tiles).
    margin_w, header_h, banner_h, scene_gap, title_h = 78, 24, 22, 10, 28
    n_s, n_m, n_c = len(scene_meta), len(METHODS), len(SCALES)
    block_h = banner_h + n_m * (TILE + PAD)
    gw = margin_w + PAD + n_c * (TILE + PAD)
    gh = title_h + header_h + n_s * (block_h + scene_gap) + PAD
    canvas = Image.new("RGB", (gw, gh), (22, 22, 22))
    draw = ImageDraw.Draw(canvas)
    font = _font(14)
    font_sm = _font(12)
    draw.text((PAD, 6), title, fill=(240, 240, 240), font=font)

    for ci, sname in enumerate(SCALES):
        x = margin_w + PAD + ci * (TILE + PAD) + max(0, TILE // 2 - 16)
        draw.text((x, title_h + 4), sname, fill=(200, 200, 200), font=font_sm)

    y0 = title_h + header_h
    for si, (sid, nick) in enumerate(scene_meta):
        top = y0 + si * (block_h + scene_gap)
        # Banner row under the global scale header; text starts in margin, clear of header
        draw.rectangle((0, top, gw, top + banner_h - 2), fill=(32, 32, 32))
        draw.text(
            (PAD + 2, top + 3),
            f"{nick}   {sid[:10]}",
            fill=(180, 180, 180),
            font=font_sm,
        )
        for mi, mname in enumerate(METHODS):
            yy = top + banner_h + mi * (TILE + PAD)
            draw.text((PAD + 2, yy + TILE // 2 - 6), mname, fill=(230, 230, 230), font=font_sm)
            for ci in range(n_c):
                x = margin_w + PAD + ci * (TILE + PAD)
                canvas.paste(tiles[si][mi][ci], (x, yy))
    return canvas


def write_fig3_panels(all_tiles: Sequence[Sequence[Sequence[Image.Image]]]) -> None:
    """Put the paper's two scenes first; keep labels legible at half README width."""
    FIG3_DIR.mkdir(parents=True, exist_ok=True)
    font = _font(30)
    margin = max(int(font.getlength(name)) for name in METHODS) + 32
    header = 56
    step = TILE + PAD
    order = sorted(range(len(SCENES)), key=lambda i: SCENES[i][0] not in BODY)
    for letter, index in zip("abcd", order):
        panel = Image.new("RGB", (margin + len(SCALES) * step, header + len(METHODS) * step), "#161616")
        draw = ImageDraw.Draw(panel)
        for col, scale in enumerate(SCALES):
            x = margin + col * step + TILE // 2
            draw.text((x, header // 2), scale, font=font, anchor="mm", fill="white")
        for row, method in enumerate(METHODS):
            y = header + row * step
            draw.text((margin - 16, y + TILE // 2), method, font=font, anchor="rm", fill="white")
            for col, tile in enumerate(all_tiles[index][row]):
                panel.paste(tile, (margin + col * step, y))
        panel.save(FIG3_DIR / f"scene_{letter}.png")


def main() -> None:
    if not SRC.is_file() and not SRC_RAW.is_file():
        raise SystemExit(f"Missing source figure: {SRC}")
    # Preserve the first GPU render for repeatable CPU relayout
    if SRC.is_file() and not SRC_RAW.is_file():
        shutil.copy2(SRC, SRC_RAW)
        print(f"Cached raw tiles source -> {SRC_RAW}", flush=True)
    src = Image.open(SRC_RAW if SRC_RAW.is_file() else SRC).convert("RGB")
    all_tiles = extract_tiles_from_old_layout(src)
    write_fig3_panels(all_tiles)

    fig4 = compose(
        all_tiles,
        SCENES,
        "Zoom-sweep 1/4x..4x  |  appendix (4 scenes)  |  GT / VolSplat / Ours",
    )
    OUT4.parent.mkdir(parents=True, exist_ok=True)
    fig4.save(OUT4)
    print(f"Wrote {OUT4}", flush=True)

    body_idx = [i for i, (sid, _) in enumerate(SCENES) if sid in BODY]
    fig2 = compose(
        [all_tiles[i] for i in body_idx],
        [SCENES[i] for i in body_idx],
        "Zoom-sweep 1/4x..4x  |  stairs + attic  |  GT / VolSplat / Ours",
    )
    fig2.save(OUT2_PNG)
    fig2.save(OUT2_PDF, "PDF", resolution=200.0)
    OUT2_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig2.save(OUT2_FIG, "PDF", resolution=200.0)
    print(f"Wrote {OUT2_PNG}", flush=True)
    print(f"Wrote {OUT2_PDF} and {OUT2_FIG}", flush=True)


if __name__ == "__main__":
    main()
