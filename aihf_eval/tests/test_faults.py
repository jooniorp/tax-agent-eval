"""Each injected fault must do exactly what faults.py says, and nothing else, or the measurements mean nothing."""

from datetime import date, timedelta

import pytest

pytest.importorskip("hedge_fund")

from hedge_fund.data.protocol import DataClient  # noqa: E402

from aihf_eval.faults import ALL_FAULTS, BACKDATE_DAYS, RATIO_FIELDS, FaultyDataClient  # noqa: E402
from aihf_eval.synthetic import SyntheticDataClient  # noqa: E402

CLEAN = SyntheticDataClient(seed=0)
T = "SYN01"
AS_OF = "2025-08-25"
ROWS = CLEAN.get_financial_metrics(T, AS_OF, limit=20)                # newest first
NEWEST, MIDDLE = ROWS[0].report_period, ROWS[5].report_period


def faulty(fault, **kw):
    return FaultyDataClient(CLEAN, fault, T, **kw)


def by_period(rows):
    return {r.report_period: r for r in rows}


def test_it_is_a_data_client_and_the_none_fault_is_the_clean_world():
    client = FaultyDataClient(CLEAN)
    assert isinstance(client, DataClient)
    assert [r.model_dump() for r in client.get_financial_metrics(T, AS_OF, limit=20)] == [r.model_dump() for r in ROWS]
    assert [r.model_dump() for r in client.get_earnings_history(T, 50)] == [r.model_dump() for r in CLEAN.get_earnings_history(T, 50)]
    assert client.get_company_facts(T) == CLEAN.get_company_facts(T)


def test_a_fault_needs_a_ticker_a_target_and_a_known_name():
    with pytest.raises(ValueError):
        FaultyDataClient(CLEAN, "no_such_fault", T)
    with pytest.raises(ValueError):
        FaultyDataClient(CLEAN, "unit_percent")                        # no ticker
    with pytest.raises(ValueError):
        FaultyDataClient(CLEAN, "unit_percent", T)                     # no target
    with pytest.raises(ValueError):
        FaultyDataClient(CLEAN, "null_field", T, target=NEWEST, field="not_a_metric")
    assert set(ALL_FAULTS) >= {"unit_percent", "backdated", "outage_empty"}


@pytest.mark.parametrize("fault", ["unit_percent", "unit_thousands", "drop_newest", "drop_middle", "null_field", "period_filter", "outage_empty"])
def test_other_tickers_are_untouched_and_the_clean_store_is_never_corrupted(fault):
    client = faulty(fault, target=MIDDLE, field="net_margin")
    other = [r.model_dump() for r in client.get_financial_metrics("SYN02", AS_OF, limit=20)]
    assert other == [r.model_dump() for r in CLEAN.get_financial_metrics("SYN02", AS_OF, limit=20)]
    client.get_financial_metrics(T, AS_OF, limit=20)
    assert [r.model_dump() for r in CLEAN.get_financial_metrics(T, AS_OF, limit=20)] == [r.model_dump() for r in ROWS]


def test_the_same_row_is_wrong_every_time_it_is_asked_for():
    client = faulty("unit_percent", target=MIDDLE)
    first = [r.model_dump() for r in client.get_financial_metrics(T, AS_OF, limit=20)]
    assert first == [r.model_dump() for r in client.get_financial_metrics(T, AS_OF, limit=20)]


def test_unit_percent_scales_the_ratios_of_one_row_only():
    got = by_period(faulty("unit_percent", target=MIDDLE).get_financial_metrics(T, AS_OF, limit=20))
    want = by_period(ROWS)
    for name in RATIO_FIELDS:
        assert getattr(got[MIDDLE], name) == pytest.approx(getattr(want[MIDDLE], name) * 100)
    assert got[MIDDLE].market_cap == want[MIDDLE].market_cap and got[MIDDLE].earnings_per_share == want[MIDDLE].earnings_per_share
    assert all(got[p] == want[p] for p in want if p != MIDDLE)


def test_unit_thousands_divides_the_market_cap_of_one_row_only():
    got = by_period(faulty("unit_thousands", target=NEWEST).get_financial_metrics(T, AS_OF, limit=20))
    want = by_period(ROWS)
    assert got[NEWEST].market_cap == pytest.approx(want[NEWEST].market_cap / 1000)
    assert got[NEWEST].return_on_equity == want[NEWEST].return_on_equity
    assert all(got[p] == want[p] for p in want if p != NEWEST)


@pytest.mark.parametrize("fault, target", [("drop_newest", NEWEST), ("drop_middle", MIDDLE)])
def test_a_dropped_row_is_gone_and_the_limit_is_still_filled_from_older_rows(fault, target):
    rows = faulty(fault, target=target).get_financial_metrics(T, AS_OF, limit=20)
    assert target not in {r.report_period for r in rows}
    assert len(rows) == 20                                              # the 21st clean row takes the freed place
    assert [r.report_period for r in rows] == sorted((r.report_period for r in rows), reverse=True)
    assert len(faulty(fault, target=target).get_financial_metrics(T, AS_OF, limit=3)) == 3


def test_null_field_blanks_one_metric_of_one_row():
    got = by_period(faulty("null_field", target=MIDDLE, field="book_value_per_share").get_financial_metrics(T, AS_OF, limit=20))
    want = by_period(ROWS)
    assert got[MIDDLE].book_value_per_share is None
    assert got[MIDDLE].model_copy(update={"book_value_per_share": want[MIDDLE].book_value_per_share}) == want[MIDDLE]
    assert all(got[p] == want[p] for p in want if p != MIDDLE)


def test_period_filter_shows_a_row_before_it_was_public_and_agrees_once_everything_is_filed():
    store = CLEAN.get_financial_metrics(T, "9999-12-31", limit=100)
    row = store[3]                                                      # a mid-history quarter
    ended, filed = date.fromisoformat(row.report_period), date.fromisoformat(row.filing_date)
    day = (ended + timedelta(days=5)).isoformat()
    assert day < row.filing_date
    client = faulty("period_filter")
    assert row.report_period not in {r.report_period for r in CLEAN.get_financial_metrics(T, day, limit=20)}
    leaked = [r for r in client.get_financial_metrics(T, day, limit=20) if r.filing_date > day]
    assert [r.report_period for r in leaked] == [row.report_period]
    assert (filed - date.fromisoformat(day)).days > 0
    late = "2030-01-01"
    assert [r.model_dump() for r in client.get_financial_metrics(T, late, limit=20)] == [r.model_dump() for r in CLEAN.get_financial_metrics(T, late, limit=20)]


def test_outage_empty_returns_nothing_for_that_ticker_on_both_paths():
    client = faulty("outage_empty")
    assert client.get_financial_metrics(T, AS_OF) == [] and client.get_earnings_history(T) == []
    assert client.get_financial_metrics("SYN02", AS_OF) and client.get_earnings_history("SYN02")
    assert client.get_company_facts(T) is not None                      # only the data calls are swallowed


# ------------------------------------------------------------------ earnings path

RECORDS = CLEAN.get_earnings_history(T, 500)
EIGHT_K = next(r for r in RECORDS if r.source_type == "8-K" and r.quarterly.eps_surprise in ("BEAT", "MISS") and r.filing_date)
TARGET = (EIGHT_K.report_period, EIGHT_K.source_type, EIGHT_K.filing_date)


def _key(r):
    return (r.report_period, r.source_type, r.filing_date)


def test_drop_record_removes_only_the_target_record():
    got = faulty("drop_record", target=TARGET).get_earnings_history(T, 500)
    assert [_key(r) for r in got] == [_key(r) for r in RECORDS if _key(r) != TARGET]


def test_surprise_flip_swaps_beat_and_miss_in_the_target_only():
    got = faulty("surprise_flip", target=TARGET).get_earnings_history(T, 500)
    flip = {"BEAT": "MISS", "MISS": "BEAT"}
    for new, old in zip(got, RECORDS):
        assert _key(new) == _key(old)
        expected = flip[old.quarterly.eps_surprise] if _key(old) == TARGET else old.quarterly.eps_surprise
        assert new.quarterly.eps_surprise == expected


def test_backdated_moves_one_filing_date_earlier_keeps_the_order_and_remembers_the_truth():
    client = faulty("backdated", target=TARGET)
    got = client.get_earnings_history(T, 500)
    early = (date.fromisoformat(EIGHT_K.filing_date) - timedelta(days=BACKDATE_DAYS)).isoformat()
    moved = [r for r in got if (r.report_period, r.source_type) == (EIGHT_K.report_period, "8-K") and r.filing_date == early]
    assert len(moved) == 1
    assert [r.filing_date or "" for r in got] == sorted((r.filing_date or "" for r in got), reverse=True)
    assert client.true_filing_date(EIGHT_K.report_period, "8-K", early) == EIGHT_K.filing_date
    assert client.true_filing_date(EIGHT_K.report_period, "8-K", "1999-01-01") == "1999-01-01"      # anything else is as shown
    assert len(got) == len(RECORDS)
    assert [_key(r) for r in CLEAN.get_earnings_history(T, 500)] == [_key(r) for r in RECORDS]      # the clean store is unchanged
