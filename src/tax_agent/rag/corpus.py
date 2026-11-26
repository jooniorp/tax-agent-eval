"""The pages of the NTS booklets as clean text with their page numbers: the corpus of the RAG evaluation.

    uv run rag-ingest                    # reads docs/sources/*.pdf, writes data/corpus/pages.jsonl

Every page keeps two numbers. `pdf_page` is the position in the PDF file (what a PDF viewer shows,
counting from 1). `printed_page` is the number printed on the page itself, which is what a person
looking in the booklet uses; it is None for the cover, the preface and blank pages. The gold set of the
evaluation cites printed pages, and `pdf_page` is for finding them in the file.

The PDFs and the extracted text are not committed (size, and the booklets are somebody else's
publication); `rag-ingest` rebuilds the text from the PDFs in `docs/sources/`.
"""
import argparse
import json
import logging
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from pypdf import PdfReader

SOURCE_DIR = Path("docs/sources")
CORPUS_PATH = Path("data/corpus/pages.jsonl")
SOURCES = {  # short id -> file in docs/sources/
    "guide": "2025-연말정산-신고안내-국세청.pdf",
    "rent": "2025-주택자금-월세액-공제의-이해-국세청.pdf",
}
RUNNING_HEADERS = (  # printed above the number on some pages
    "원천징수의무자를 위한", "2025년 연말정산 신고안내", "연말정산 월세액 주택자금공제의 이해",
)
MIN_TEXT_CHARS = 50  # fewer characters than this: a cover, a picture or a blank page

_PRIVATE_USE = re.compile("[-]")  # bullet glyphs of the booklet's fonts, no meaning as text
_CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f]")
_NUMBER_LINE = re.compile(r"^(?:[•·∙●■▪]+\s*)?(\d{1,3})(?:\s*[•·∙●■▪]+)?$")  # "133", "•• 35" or "34 ••"
_READABLE = re.compile(r"[가-힣0-9A-Za-z\s.,:;()%/·○●※~&'’“”\"\-]")


@dataclass(frozen=True)
class Page:
    source: str  # key of SOURCES
    pdf_page: int  # position in the PDF, from 1
    printed_page: int | None  # the number printed on the page; None when there is none
    text: str  # the body, without the running header and the page number


def clean(text: str) -> str:
    """Plain text: no non-breaking spaces, no private-use glyphs, no control characters, tidy spaces and blank lines."""
    text = _CONTROL.sub("", _PRIVATE_USE.sub("", text.replace("\xa0", " ")))
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def split_header(text: str) -> tuple[int | None, str]:
    """The printed page number (a line with only the number among the first four lines) and the body without it
    and without the running header printed above it. No such line: (None, the text unchanged)."""
    lines = text.splitlines()
    first = [i for i, line in enumerate(lines) if line.strip()][:4]
    for i in first:
        match = _NUMBER_LINE.match(lines[i].strip())
        if match:
            drop = {i} | {j for j in first if j < i and lines[j].strip() in RUNNING_HEADERS}
            return int(match.group(1)), "\n".join(line for k, line in enumerate(lines) if k not in drop).strip()
    return None, text


def is_readable(text: str, min_chars: int = MIN_TEXT_CHARS, min_share: float = 0.7) -> bool:
    """False for a page with too little text or with text that came out as garbage (a cover with an odd font encoding)."""
    return len(text) >= min_chars and len(_READABLE.findall(text)) / len(text) >= min_share


def read_pdf(source: str, path: Path, only: Iterable[int] | None = None) -> list[Page]:
    """The pages of one PDF. `only` limits it to those pdf pages (from 1)."""
    logging.getLogger("pypdf").setLevel(logging.ERROR)  # it warns about every odd font, once per page
    reader = PdfReader(str(path))
    wanted = set(only) if only is not None else None
    pages = []
    for number, raw in enumerate(reader.pages, 1):
        if wanted is not None and number not in wanted:
            continue
        try:
            text = raw.extract_text() or ""
        except Exception:  # a page that cannot be read is an empty page, not a failed ingestion
            text = ""
        printed, body = split_header(clean(text))
        pages.append(Page(source, number, printed, body))
    return pages


def page_offset(pages: list[Page]) -> tuple[int | None, list[Page]]:
    """The usual difference pdf_page - printed_page, and the pages that break it (a wrongly read number)."""
    offsets = Counter(p.pdf_page - p.printed_page for p in pages if p.printed_page is not None)
    if not offsets:
        return None, []
    usual = offsets.most_common(1)[0][0]
    return usual, [p for p in pages if p.printed_page is not None and p.pdf_page - p.printed_page != usual]


def save_pages(pages: list[Page], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(p), ensure_ascii=False) + "\n" for p in pages), encoding="utf-8")


def load_pages(path: Path = CORPUS_PATH) -> list[Page]:
    return [Page(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(source: str, pages: list[Page]) -> str:
    usual, breaking = page_offset(pages)
    printed = sum(p.printed_page is not None for p in pages)
    short = sum(len(p.text) < MIN_TEXT_CHARS for p in pages)
    garbled = sum(len(p.text) >= MIN_TEXT_CHARS and not is_readable(p.text) for p in pages)
    chars = sum(len(p.text) for p in pages)
    return (f"{source}: {len(pages)} pages · {chars:,} characters · printed number on {printed} · "
            f"too short {short} · unreadable {garbled} · pdf page - printed page = {usual} (breaking it: {len(breaking)})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rag-ingest", description="Read the NTS booklets into page-level text.")
    parser.add_argument("--source-dir", default=str(SOURCE_DIR))
    parser.add_argument("--out", default=str(CORPUS_PATH))
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    everything: list[Page] = []
    for source, filename in SOURCES.items():
        path = Path(args.source_dir) / filename
        if not path.exists():
            print(f"{source}: {path} not found, skipped")
            continue
        pages = read_pdf(source, path)
        print(summarize(source, pages))
        everything += pages
    if everything:
        save_pages(everything, Path(args.out))
        print(f"saved {args.out} ({len(everything)} pages)")
