from pathlib import Path

import pytest

from tax_agent.rag import corpus
from tax_agent.rag.corpus import Page, clean, is_readable, load_pages, page_offset, save_pages, split_header

SOURCE_DIR = Path(__file__).resolve().parent.parent / "docs" / "sources"
needs_pdfs = pytest.mark.skipif(
    not all((SOURCE_DIR / name).exists() for name in corpus.SOURCES.values()),
    reason="the NTS booklets are not committed (docs/sources/*.pdf)",
)


def test_clean_removes_what_has_no_meaning_as_text_and_tidies_the_spaces():
    raw = "공제\xa0한도  300만원\x15\n\n\n\n  - 항목   하나\t둘  \n"
    assert clean(raw) == "공제 한도 300만원\n\n- 항목 하나 둘"


def test_a_bare_number_among_the_first_lines_is_the_printed_page_and_leaves_the_body():
    assert split_header("133\n⑥ 다음의 어느 하나에 해당하는 금액\n- 최저사용금액") == (133, "⑥ 다음의 어느 하나에 해당하는 금액\n- 최저사용금액")


def test_the_running_header_above_the_number_goes_too():
    text = "원천징수의무자를 위한\n2025년 연말정산 신고안내\n118\n○ 취득당시 부부 공동 명의"
    assert split_header(text) == (118, "○ 취득당시 부부 공동 명의")
    assert split_header("연말정산 월세액 주택자금공제의 이해\n34 ••\n세대주가 지급한 경우") == (34, "세대주가 지급한 경우")  # number then dots
    assert split_header("•• 35\n19 월세액 세액공제시") == (35, "19 월세액 세액공제시")  # dots then number


def test_text_that_only_looks_like_a_page_number_is_not_taken_for_one():
    for text in ("2025년 연말정산\n본문이 이어진다", "2025\n본문", "i\n1부\n본문", "본문 첫 줄\n둘째 줄\n셋째 줄\n넷째 줄\n12\n다섯째", ""):
        assert split_header(text) == (None, text), text  # a year, a roman numeral, a number on the fifth line, nothing


def test_garbled_or_nearly_empty_pages_are_not_readable():
    assert is_readable("카드 소득공제는 신용카드 사용액에서 총급여의 25%를 넘는 부분에 대해 공제율을 곱한다. 한도는 300만 원이다.")
    assert not is_readable("카드 소득공제")  # too short: a cover, a picture or a blank page
    assert not is_readable("ḗᇷ‼ᣗ" * 30)  # text that came out as garbage


def test_the_usual_difference_between_pdf_and_printed_pages_and_the_pages_that_break_it():
    pages = [Page("guide", 10 + n, n, "본문") for n in range(1, 6)] + [Page("guide", 20, 9, "본문"), Page("guide", 1, None, "표지")]
    usual, breaking = page_offset(pages)
    assert usual == 10 and [p.pdf_page for p in breaking] == [20]
    assert page_offset([Page("guide", 1, None, "표지")]) == (None, [])


def test_pages_survive_a_round_trip_through_the_corpus_file(tmp_path):
    pages = [Page("guide", 151, 133, "최저사용금액 × 15%"), Page("rent", 1, None, "")]
    save_pages(pages, tmp_path / "corpus" / "pages.jsonl")  # the folder is created
    assert load_pages(tmp_path / "corpus" / "pages.jsonl") == pages


def test_ingestion_skips_a_missing_booklet_and_writes_nothing_when_there_is_nothing(tmp_path, capsys):
    corpus.main(["--source-dir", str(tmp_path), "--out", str(tmp_path / "out.jsonl")])
    assert "not found, skipped" in capsys.readouterr().out and not (tmp_path / "out.jsonl").exists()


@needs_pdfs
def test_the_card_deduction_page_of_the_guide_is_found_by_its_printed_number():
    path = SOURCE_DIR / corpus.SOURCES["guide"]
    pages = {p.printed_page: p for p in corpus.read_pdf("guide", path, only=[151, 152])}
    card = pages[133]
    assert card.pdf_page == 151 and card.text.startswith("⑥ 다음의 어느 하나에 해당하는 금액")  # the number line is gone
    assert "최저사용금액(총급여액의 25%)" in card.text
    assert pages[134].pdf_page == 152 and "원천징수의무자를 위한" not in pages[134].text.splitlines()[0]  # an even page has a header


@needs_pdfs
def test_the_rent_booklet_prints_its_page_numbers_with_dots():
    path = SOURCE_DIR / corpus.SOURCES["rent"]
    pages = {p.pdf_page: p for p in corpus.read_pdf("rent", path, only=[40, 41])}
    assert (pages[40].printed_page, pages[41].printed_page) == (34, 35)  # "34 ••" under a running header, and "•• 35"
    assert "기준시가" in pages[41].text and "••" not in pages[41].text.splitlines()[0]


@needs_pdfs
def test_every_printed_number_of_the_guide_agrees_with_one_fixed_offset():
    pages = corpus.read_pdf("guide", SOURCE_DIR / corpus.SOURCES["guide"])
    usual, breaking = page_offset(pages)
    assert usual == 18 and breaking == []  # a wrongly read number would show up here
    assert sum(p.printed_page is not None for p in pages) >= 390 and all(is_readable(p.text) for p in pages if len(p.text) >= corpus.MIN_TEXT_CHARS)
