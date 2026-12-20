import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mk = _load("make_demo_gif")        # imports Pillow only inside the drawing functions
cap = _load("capture_demo")
TRANSCRIPT = ROOT / "docs" / "demo" / "transcript.txt"


def test_cells_count_korean_as_two_and_wrap_at_the_cell_width():
    assert mk.cells("abc") == 3
    assert mk.cells("한글") == 4
    assert mk.cells("a한") == 3
    assert mk.wrap("abcdef", 4) == ["abcd", "ef"]
    assert mk.wrap("한한한", 4) == ["한한", "한"]      # a wide character is never split across the edge
    assert mk.wrap("", 4) == [""]


def test_parse_transcript_splits_scenes_commands_and_output():
    text = "%% captured today\n%% scene\n$ run a\nline 1\n\nline 3\n%% scene\n$ run b\nout\n"
    scenes = mk.parse_transcript(text)
    assert scenes == [[("cmd", "run a"), ("out", "line 1"), ("out", ""), ("out", "line 3")], [("cmd", "run b"), ("out", "out")]]
    with pytest.raises(ValueError):
        mk.parse_transcript("stray line before any scene\n")


def test_capture_output_round_trips_and_rejects_marker_lookalikes():
    scenes = [{"shown": "cmd one", "lines": ["a", "", "b"]}, {"shown": "cmd two", "lines": ["c"]}]
    parsed = mk.parse_transcript(cap.format_transcript(scenes, "2026-01-01"))
    assert parsed == [[("cmd", "cmd one"), ("out", "a"), ("out", ""), ("out", "b")], [("cmd", "cmd two"), ("out", "c")]]
    with pytest.raises(ValueError):
        cap.format_transcript([{"shown": "x", "lines": ["$ looks like a command"]}], "2026-01-01")
    with pytest.raises(ValueError):
        cap.format_transcript([{"shown": "x", "lines": ["%% scene"]}], "2026-01-01")


def test_timeline_types_the_command_then_reveals_output_line_by_line():
    scene = [("cmd", "echo hello world"), ("out", "hello world"), ("out", "PASS 1.0s")]
    frames = mk.scene_timeline(scene)
    screens = [rows for rows, _ in frames]
    assert screens[0] == []                                              # starts on an empty screen
    typed = [rows[-1][1] for rows in screens if rows and rows[-1][0] == "cmd"]
    assert typed[0] == "$ e" and typed[-1] == "$ echo hello world"      # typed a few characters at a time
    assert screens[-1][-2:] == [("fg", "hello world"), ("green", "PASS 1.0s")]   # output keeps its colour class
    assert frames[-1][1] == mk.SCENE_END_MS                                # the last screen is held


def test_line_style_marks_pass_fail_and_log_lines():
    assert mk.line_style("out", "  card-01    PASS  4.62s") == "green"
    assert mk.line_style("out", "card-02 FAIL") == "red"
    assert mk.line_style("out", "[eval] 3 items") == "dim"
    assert mk.line_style("out", "[answer]") == "fg"
    assert mk.line_style("cmd", "docker run") == "cmd"


def test_visible_keeps_only_the_last_rows():
    rows = [("fg", str(i)) for i in range(30)]
    assert mk.visible(rows, 20)[0] == ("fg", "10") and len(mk.visible(rows, 20)) == 20


@pytest.mark.skipif(not TRANSCRIPT.exists(), reason="docs/ is not part of the Docker image")
def test_committed_transcript_parses_and_holds_no_local_paths():
    text = TRANSCRIPT.read_text(encoding="utf-8")
    scenes = mk.parse_transcript(text)
    assert len(scenes) == 3
    assert scenes[2][0] == ("cmd", 'docker run --rm tax-agent-eval fault-eval | tail -3')
    for needle in ("C:\\", "/Users/", "AppData", "@"):          # the repository is public: no local paths, no e-mail
        assert needle not in text, needle


def test_a_frame_renders_when_pillow_and_a_font_are_available():
    pytest.importorskip("PIL")
    try:
        fonts = mk.find_font()
    except SystemExit:
        pytest.skip("no monospaced Korean font on this machine")
    image = mk.render_frame([("cmd", "$ echo 한글"), ("green", "PASS")], fonts, cursor=True)
    cell = int(fonts[0].getlength("M"))
    assert image.size == (mk.PAD * 2 + mk.COLS * cell, mk.TITLE_HEIGHT + mk.PAD * 2 + mk.ROWS * mk.LINE_HEIGHT)
    assert len(image.getcolors(maxcolors=100000)) > 3                                # text was actually drawn
