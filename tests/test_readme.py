import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
RUNNING = ROOT / "docs" / "running.md"
PAGES = [README, ROOT / "docs" / "results.md", RUNNING]

# The Docker image ships README.md but not docs/.
needs_docs = pytest.mark.skipif(not RUNNING.exists(), reason="docs/ is not in the Docker image")


def anchors(path: Path) -> set[str]:
    """Heading anchors the way GitHub builds them: lower case, punctuation dropped, each space a hyphen."""
    text = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.M | re.S)
    headings = re.findall(r"^#+ (.+)$", text, flags=re.M)
    return {re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-") for heading in headings}


def test_readme_keeps_its_disclaimer():
    """The README promises 'scope and disclaimer'; the disclaimer text itself must not silently disappear."""
    text = README.read_text(encoding="utf-8")
    assert "## 범위와 면책" in text
    section = text.split("## 범위와 면책", 1)[1].split("\n## ", 1)[0]
    assert "mock 데모" in section
    assert "세무 자문" in section
    assert "투자 조언" in section


def test_readme_stays_short():
    """Details belong in docs/results.md and docs/running.md; the README once grew to 400 lines."""
    assert len(README.read_text(encoding="utf-8").splitlines()) <= 120


@needs_docs
def test_running_guide_names_every_documented_command():
    """Every console script that the running guide is expected to cover is mentioned."""
    text = RUNNING.read_text(encoding="utf-8")
    for command in ("tax-agent", "eval", "fault-eval", "fault-agent", "sim-eval", "sim-agent", "eval-judge", "eval-compare"):
        assert f"uv run {command}" in text, command


@needs_docs
@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_relative_links_lead_somewhere(page):
    """Each relative link points at an existing file, and at an existing heading when it has an anchor."""
    for link in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
        if link.startswith("http"):
            continue
        target, _, anchor = link.partition("#")
        path = (page.parent / target).resolve() if target else page
        assert path.exists(), link
        if anchor:
            assert anchor in anchors(path), link


@needs_docs
@pytest.mark.parametrize("page", [README, *sorted((ROOT / "docs").glob("*.md"))], ids=lambda page: page.name)
def test_no_accidental_strikethrough(page):
    """GitHub strikes out the text between two single tildes, so '2~3 ... 5~6' in one paragraph loses its ranges."""
    text = re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.M | re.S)
    for line in text.splitlines():
        prose = re.sub(r"`+[^`]*`+", "", line)
        assert len(re.findall(r"(?<![~\\])~(?!~)", prose)) < 2, line[:120]
