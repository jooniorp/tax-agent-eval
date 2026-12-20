from pathlib import Path

README = Path(__file__).resolve().parent.parent / "README.md"


def test_readme_keeps_its_disclaimer():
    """The README promises 'scope and disclaimer'; the disclaimer text itself must not silently disappear."""
    text = README.read_text(encoding="utf-8")
    assert "## 범위와 면책" in text
    section = text.split("## 범위와 면책", 1)[1].split("\n## ", 1)[0]
    assert "mock 데모" in section
    assert "세무 자문" in section
    assert "투자 조언" in section


def test_readme_names_every_documented_command():
    """Every console script in pyproject.toml that the README run section is expected to cover is mentioned."""
    text = README.read_text(encoding="utf-8")
    for command in ("tax-agent", "eval", "fault-eval", "fault-agent", "sim-eval", "sim-agent", "eval-judge", "eval-compare"):
        assert command in text, command
