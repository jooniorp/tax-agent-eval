"""The made-up prices and the guard that acts on the row checks (milestone 14)."""

import pytest

from aihf_eval.faults import FaultyDataClient
from aihf_eval.guard import GuardedDataClient
from aihf_eval.market import INDEX, MarketClient, sessions
from aihf_eval.synthetic import SyntheticDataClient

TICKER = "SYN01"


@pytest.fixture(scope="module")
def clean():
    return MarketClient(SyntheticDataClient(seed=3), seed=3)


def periods(data, as_of, limit=20):
    return [r.report_period for r in data.get_financial_metrics(TICKER, as_of, limit=limit)]


def test_prices_cover_exactly_the_weekdays_asked_for_and_repeat_with_the_seed(clean):
    bars = clean.get_prices(TICKER, "2024-07-01", "2024-07-14")
    assert [b.time for b in bars] == sessions("2024-07-01", "2024-07-14") and len(bars) == 10
    assert all(b.low <= min(b.open, b.close) and max(b.open, b.close) <= b.high and b.close > 0 for b in bars)
    again = MarketClient(SyntheticDataClient(seed=3), seed=3).get_prices(TICKER, "2024-07-01", "2024-07-14")
    other = MarketClient(SyntheticDataClient(seed=3), seed=4).get_prices(TICKER, "2024-07-01", "2024-07-14")
    assert again == bars and other != bars
    assert clean.get_prices(INDEX, "2024-07-01", "2024-07-01") and clean.get_prices("NOPE", "2024-07-01", "2024-07-14") == []
    with pytest.raises(NotImplementedError):
        clean.get_prices(TICKER, "2024-07-01", "2024-07-01", interval="minute")


def test_the_guard_leaves_unflagged_rows_alone(clean):
    rows = clean.get_financial_metrics(TICKER, "2025-03-03", limit=20)
    for action in ("block", "repair"):
        guard = GuardedDataClient(clean, action)
        assert guard.flags(TICKER, "2025-03-03", limit=20) == []
        assert guard.get_financial_metrics(TICKER, "2025-03-03", limit=20) == rows
    with pytest.raises(ValueError):
        GuardedDataClient(clean, "ignore")


def test_repair_gives_back_the_public_history_and_block_hides_the_company(clean):
    early = FaultyDataClient(clean, "period_filter", TICKER)
    as_of = "2025-12-31"                                            # the quarter that ends today is not public yet, and the history is longer than the limit
    assert periods(early, as_of)[0] == "2025-12-31" != periods(clean, as_of)[0]
    repaired = GuardedDataClient(early, "repair").get_financial_metrics(TICKER, as_of, limit=20)
    assert repaired == clean.get_financial_metrics(TICKER, as_of, limit=20) and len(repaired) == 20
    assert GuardedDataClient(early, "block").get_financial_metrics(TICKER, as_of, limit=20) == []


def test_repair_blanks_only_the_values_that_jumped(clean):
    faulty = FaultyDataClient(clean, "unit_percent", TICKER, target="2024-09-30")
    truth = clean.get_financial_metrics(TICKER, "2025-03-03", limit=20)
    repaired = GuardedDataClient(faulty, "repair").get_financial_metrics(TICKER, "2025-03-03", limit=20)
    for was, now in zip(truth, repaired, strict=True):
        before, after = was.model_dump(), now.model_dump()
        changed = {k for k in before if before[k] != after[k]}
        if was.report_period == "2024-09-30":
            assert changed and changed <= {"return_on_equity", "gross_margin", "operating_margin", "net_margin"}
            assert all(after[k] is None for k in changed)
        else:
            assert not changed
    assert GuardedDataClient(faulty, "repair").get_financial_metrics(TICKER, "2025-03-03", limit=20) == repaired      # the store is not touched


def test_a_missing_newest_filing_is_blocked_while_it_is_the_newest_and_passes_as_a_gap_later(clean):
    faulty = FaultyDataClient(clean, "drop_newest", TICKER, target="2024-09-30")
    guard = GuardedDataClient(faulty, "repair")
    assert {f.check for f in guard.flags(TICKER, "2024-12-31", limit=20)} == {"stale"}
    assert guard.get_financial_metrics(TICKER, "2024-12-31", limit=20) == []
    assert {f.check for f in guard.flags(TICKER, "2025-03-03", limit=20)} == {"gap"}
    assert guard.get_financial_metrics(TICKER, "2025-03-03", limit=20) == faulty.get_financial_metrics(TICKER, "2025-03-03", limit=20)
    assert GuardedDataClient(faulty, "block").get_financial_metrics(TICKER, "2025-03-03", limit=20) == []
