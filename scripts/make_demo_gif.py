"""Replay a captured transcript (docs/demo/transcript.txt) as an animated terminal GIF (docs/img/demo.gif).

    uv run --group demo python scripts/make_demo_gif.py

This is NOT a screen recording. scripts/capture_demo.py ran the real commands in the Docker image and saved their
output; this script re-draws that text with a typing animation. The window title says so in every frame. Pillow is
only in the optional `demo` dependency group, so the CI and the Docker image do not install it.

Korean needs a monospaced font whose Hangul is exactly twice as wide as its Latin letters (cell grid). The script
looks for GulimChe on Windows or D2Coding / NanumGothicCoding on Linux; set DEMO_FONT=<path>[,<ttc index>] to use
another. Latin letters and symbols are drawn with a separate Latin monospace font when one is found (Consolas,
DejaVu Sans Mono), because GulimChe draws the letter O almost like a zero, which would misread the pass marks.
"""
from __future__ import annotations

import argparse
import os
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRANSCRIPT = ROOT / "docs" / "demo" / "transcript.txt"
DEFAULT_OUT = ROOT / "docs" / "img" / "demo.gif"

COLS = 100            # terminal width in cells (a Korean character takes 2 cells)
ROWS = 20             # terminal height in rows
FONT_SIZE = 16
LINE_HEIGHT = 20
PAD = 16
TITLE_HEIGHT = 32
TITLE = "tax-agent-eval · 실제 실행 출력을 재생한 화면(녹화 아님) · 가상 사용자 데이터"

TYPE_CHUNK = 3        # characters typed per frame
TYPE_MS = 45
LINE_MS = 70          # one output line appears
AFTER_TYPE_MS = 600   # pause between pressing Enter and the first output line
SCENE_END_MS = 2600
START_MS = 500

BG = (24, 26, 31)
FG = (212, 212, 212)
PROMPT = (106, 200, 120)
DIM = (128, 134, 148)
GREEN = (106, 200, 120)
RED = (235, 110, 110)
TITLE_BG = (40, 43, 51)

LATIN_CANDIDATES = [
    "C:/Windows/Fonts/consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/Library/Fonts/Menlo.ttc",
]

FONT_CANDIDATES = [
    ("C:/Windows/Fonts/gulim.ttc", 1),                      # GulimChe (Windows)
    ("/usr/share/fonts/truetype/nanum/NanumGothicCoding.ttf", 0),
    ("/usr/share/fonts/truetype/d2coding/D2Coding.ttf", 0),
    ("/usr/share/fonts/truetype/D2Coding/D2Coding.ttf", 0),
    ("/Library/Fonts/D2Coding.ttf", 0),
]


# ---------- pure helpers (tested without Pillow) ----------

def char_cells(ch: str) -> int:
    """Cells one character takes in the terminal grid: 2 for wide (Korean, full-width), 0 for combining, else 1."""
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def cells(text: str) -> int:
    return sum(char_cells(c) for c in text)


def wrap(text: str, width: int = COLS) -> list[str]:
    """Hard-wrap at `width` cells like a terminal does (no word breaking). An empty line stays one empty line."""
    lines, cur, used = [], "", 0
    for ch in text:
        w = char_cells(ch)
        if used + w > width:
            lines.append(cur)
            cur, used = "", 0
        cur += ch
        used += w
    lines.append(cur)
    return lines


def parse_transcript(text: str) -> list[list[tuple[str, str]]]:
    """-> scenes; a scene is a list of ("cmd" | "out", text). See scripts/capture_demo.py for the format."""
    scenes: list[list[tuple[str, str]]] = []
    for raw in text.splitlines():
        if raw.startswith("%%"):
            if raw[2:].strip() == "scene":
                scenes.append([])
            continue
        if not scenes:
            raise ValueError("transcript has content before the first '%% scene'")
        if raw.startswith("$ "):
            scenes[-1].append(("cmd", raw[2:]))
        else:
            scenes[-1].append(("out", raw))
    return [s for s in scenes if s]


def line_style(kind: str, text: str) -> str:
    """Colour class of an output line."""
    if kind == "cmd":
        return "cmd"
    if re.search(r"\bFAIL\b", text):
        return "red"
    if re.search(r"\bPASS\b", text):
        return "green"
    if text.startswith("[") and ("]" in text[:12]) and not text.startswith("[answer]") and not text.startswith("[tool"):
        return "dim"
    return "fg"


def scene_timeline(scene: list[tuple[str, str]]) -> list[tuple[list[tuple[str, str]], int]]:
    """-> [(screen, duration_ms)]; a screen is a list of (style, text) rows (already wrapped, not yet scrolled)."""
    frames: list[tuple[list[tuple[str, str]], int]] = [([], START_MS)]
    rows: list[tuple[str, str]] = []
    for kind, text in scene:
        if kind == "cmd":
            full = "$ " + text
            for end in list(range(TYPE_CHUNK, len(full), TYPE_CHUNK)) + [len(full)]:
                typed = wrap(full[:end])
                frames.append((rows + [("cmd", t) for t in typed], TYPE_MS))
            rows = rows + [("cmd", t) for t in wrap(full)]
            frames[-1] = (rows, AFTER_TYPE_MS)
        else:
            style = line_style("out", text)
            for part in wrap(text):
                rows = rows + [(style, part)]
                frames.append((rows, LINE_MS))
    frames[-1] = (frames[-1][0], SCENE_END_MS)
    return frames


def visible(rows: list[tuple[str, str]], count: int = ROWS) -> list[tuple[str, str]]:
    """The last `count` rows: older rows scrolled off the top."""
    return rows[-count:]


# ---------- drawing (needs Pillow) ----------

def find_font(size: int = FONT_SIZE):
    """-> (cjk_font, latin_font). The Latin font is scaled so that its letters are exactly one cell wide."""
    from PIL import ImageFont

    spec = os.environ.get("DEMO_FONT")
    candidates = []
    if spec:
        path, _, idx = spec.partition(",")
        candidates.append((path, int(idx or 0)))
    candidates += FONT_CANDIDATES
    cjk = None
    for path, index in candidates:
        if Path(path).is_file():
            font = ImageFont.truetype(path, size, index=index)
            if abs(font.getlength("한") - 2 * font.getlength("M")) < 1.0:   # monospaced cell grid
                cjk = font
                break
    if cjk is None:
        raise SystemExit("no monospaced Korean font found; set DEMO_FONT=<path>[,<ttc index>] (see the module docstring)")
    cell = cjk.getlength("M")
    latin = cjk
    for path in LATIN_CANDIDATES:
        if Path(path).is_file():
            probe = ImageFont.truetype(path, size)
            scaled = size * cell / probe.getlength("M")                      # advance of "M" becomes one cell
            latin = ImageFont.truetype(path, scaled)
            break
    return cjk, latin


def draw_text(draw, x0: int, y_baseline: int, text: str, fonts, colour, cell_w: int) -> None:
    """Draw `text` on the cell grid: Hangul and other wide characters with the CJK font, the rest with the Latin one."""
    cjk, latin = fonts
    x = 0
    for ch in text:
        w = char_cells(ch)
        if ch != " " and w:
            font = cjk if (w == 2 or ord(ch) > 0x2FFF) else latin
            draw.text((x0 + x * cell_w, y_baseline), ch, font=font, fill=colour, anchor="ls")
        x += w


def render_frame(rows: list[tuple[str, str]], fonts, cursor: bool = False):
    from PIL import Image, ImageDraw

    cjk, latin = fonts
    cell_w = int(cjk.getlength("M"))
    baseline = cjk.getmetrics()[0] + 2
    width = PAD * 2 + COLS * cell_w
    height = TITLE_HEIGHT + PAD * 2 + ROWS * LINE_HEIGHT
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, TITLE_HEIGHT], fill=TITLE_BG)
    draw_text(draw, PAD, 7 + baseline - 2, TITLE, fonts, DIM, cell_w)
    colours = {"cmd": FG, "fg": FG, "dim": DIM, "green": GREEN, "red": RED}
    y = TITLE_HEIGHT + PAD
    shown = visible(rows)
    for style, text in shown:
        if style == "cmd" and text.startswith("$"):
            draw_text(draw, PAD, y + baseline, "$", fonts, PROMPT, cell_w)
            draw_text(draw, PAD + cell_w, y + baseline, text[1:], fonts, colours[style], cell_w)
        else:
            draw_text(draw, PAD, y + baseline, text, fonts, colours[style], cell_w)
        y += LINE_HEIGHT
    if cursor and shown:
        last = shown[-1][1]
        cx = PAD + cells(last) * cell_w
        cy = TITLE_HEIGHT + PAD + (len(shown) - 1) * LINE_HEIGHT
        draw.rectangle([cx, cy + 2, cx + cell_w - 1, cy + LINE_HEIGHT - 3], fill=FG)
    return img


def build_gif(scenes, out: Path, fonts) -> tuple[int, int]:
    from PIL import Image

    sample_rows = [("cmd", "$ sample"), ("green", "PASS"), ("red", "FAIL"), ("dim", "[eval] sample"), ("fg", "한글 text 123")]
    palette = render_frame(sample_rows, fonts).quantize(colors=48, method=Image.Quantize.MEDIANCUT)
    images, durations = [], []
    for scene in scenes:
        timeline = scene_timeline(scene)
        for i, (rows, ms) in enumerate(timeline):
            typing = ms == TYPE_MS or ms == AFTER_TYPE_MS      # the cursor shows while a command is being typed
            frame = render_frame(rows, fonts, cursor=typing)
            images.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
            durations.append(ms)
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=False, disposal=1)
    return len(images), sum(durations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--transcript", default=str(DEFAULT_TRANSCRIPT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    scenes = parse_transcript(Path(args.transcript).read_text(encoding="utf-8"))
    frames, total_ms = build_gif(scenes, Path(args.out), find_font())
    size = Path(args.out).stat().st_size
    print(f"[demo-gif] {len(scenes)} scenes, {frames} frames, {total_ms / 1000:.1f}s, {size / 1024:.0f} KB -> {args.out}")


if __name__ == "__main__":
    main()
