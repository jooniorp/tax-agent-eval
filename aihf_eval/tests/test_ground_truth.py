"""On CLEAN data the target's pipeline must agree with the independent recomputation.

If it does not, either `aihf_eval/truth.py` misreads a definition or the target has a bug; both are findings.
Only after this agrees do faults injected into the data mean anything.
"""

from datetime import date, timedelta

import pytest

pytest.importorskip("hedge_fund")

from hedge_fund.features.snapshot import InsufficientData, build_snapshot  # noqa: E402
from hedge_fund.signals.pead import PEADModel  # noqa: E402

from aihf_eval.synthetic import TICKERS, SyntheticDataClient  # noqa: E402
from aihf_eval.truth import MIN_PERIODS, expected_aggregates, expected_pead, mismatches  # noqa: E402

CLIENT = SyntheticDataClient(seed=0)
# Several dates per year, including days between a quarter end and its filing (the look-ahead window).
AS_OF_DATES = [f"{year}-{md}" for year in (2022, 2023, 2024, 2025) for md in ("01-15", "03-20", "05-10", "08-25", "11-30")]


@pytest.mark.parametrize("ticker", TICKERS)
def test_snapshot_aggregates_match_the_independent_recomputation(ticker):
    checked = 0
    for as_of in AS_OF_DATES:
        truth = expected_aggregates(CLIENT.get_financial_metrics(ticker, as_of, limit=20))
        snapshot = build_snapshot(ticker, as_of, CLIENT)
        assert truth is not None
        assert mismatches(snapshot, truth) == {}, (ticker, as_of)
        checked += 1
    assert checked == len(AS_OF_DATES)


def test_the_comparison_notices_a_wrong_value():
    metrics = CLIENT.get_financial_metrics("SYN01", "2025-03-20", limit=20)
    truth = expected_aggregates(metrics)
    snapshot = build_snapshot("SYN01", "2025-03-20", CLIENT)
    assert mismatches(snapshot, truth) == {}
    snapshot.roe_avg = (snapshot.roe_avg or 0) + 0.01
    snapshot.eps_growth_yoy = None
    assert set(mismatches(snapshot, truth)) == {"roe_avg", "eps_growth_yoy"}


def test_a_silently_dropped_row_is_visible_against_the_truth():
    """The point of the truth: faulty data goes in, and the clean-data truth shows what the pipeline got wrong."""

    class DropsTheNewestRow:
        def __getattr__(self, name):
            return getattr(CLIENT, name)

        def get_financial_metrics(self, ticker, end_date, period="ttm", limit=10):
            return CLIENT.get_financial_metrics(ticker, end_date, period, limit + 1)[1:]     # the newest filing is lost

    as_of = "2025-08-25"
    truth = expected_aggregates(CLIENT.get_financial_metrics("SYN01", as_of, limit=20))
    wrong = build_snapshot("SYN01", as_of, DropsTheNewestRow())
    assert mismatches(build_snapshot("SYN01", as_of, CLIENT), truth) == {}
    assert mismatches(wrong, truth), "a lost filing did not change any aggregate"


def test_missing_prints_and_a_non_positive_year_ago_eps_follow_the_stated_rules():
    sparse = expected_aggregates(CLIENT.get_financial_metrics("SYN07", "2025-11-30", limit=20))
    assert sparse["roe_avg"] is not None and sparse["gross_margin_trend"] is not None      # skipped, not zero
    early = expected_aggregates(CLIENT.get_financial_metrics("SYN08", "2022-01-15", limit=20))
    assert early["eps_growth_yoy"] is None                                                  # year-ago EPS was not positive
    assert sum(1 for t in TICKERS for a in AS_OF_DATES
               if expected_aggregates(CLIENT.get_financial_metrics(t, a, limit=20))["eps_growth_yoy"] is None) >= 1


def test_too_little_history_is_refused_by_both():
    as_of = "2020-12-15"                                         # only the first filings are public
    metrics = CLIENT.get_financial_metrics("SYN01", as_of, limit=20)
    assert len(metrics) < MIN_PERIODS
    assert expected_aggregates(metrics) is None
    with pytest.raises(InsufficientData):
        build_snapshot("SYN01", as_of, CLIENT)


@pytest.mark.parametrize("ticker", TICKERS)
def test_pead_conviction_matches_the_rule_every_day_for_four_years(ticker):
    history = CLIENT.get_earnings_history(ticker, limit=500)
    model = PEADModel(earnings_limit=500)
    day, end = date(2022, 1, 1), date(2025, 12, 31)
    fired = {1.0: 0, -1.0: 0, 0.0: 0}
    while day <= end:
        as_of = day.isoformat()
        got = model.predict(ticker, as_of, CLIENT).value
        want = expected_pead(history, as_of)
        assert got == want, (ticker, as_of, got, want)
        fired[want] += 1
        day += timedelta(days=1)
    assert fired[0.0] > 0 and fired[1.0] + fired[-1.0] > 0, fired          # the rule fired for this company at some point


def test_across_the_world_the_rule_fires_in_both_directions():
    directions = set()
    for ticker in TICKERS:
        history = CLIENT.get_earnings_history(ticker, limit=500)
        day = date(2022, 1, 1)
        while day <= date(2025, 12, 31):
            directions.add(expected_pead(history, day.isoformat()))
            day += timedelta(days=1)
    assert directions == {1.0, 0.0, -1.0}


def test_pead_rule_variants_agree_too():
    history = CLIENT.get_earnings_history("SYN02", limit=500)
    loose = PEADModel(earnings_limit=500, announcement_only=False, signal_window_days=10)
    day = date(2023, 1, 1)
    while day <= date(2024, 12, 31):
        as_of = day.isoformat()
        assert loose.predict("SYN02", as_of, CLIENT).value == expected_pead(history, as_of, window_days=10, announcement_only=False), as_of
        day += timedelta(days=3)


def test_the_default_history_limit_hides_old_quarters_from_a_backtest():
    """The target asks for only the latest 8 records, so an old date sees an empty history. The truth, given the
    same records the data layer returned, says the same. This is a property of the target, recorded here."""
    as_of = "2022-02-20"
    default_model = PEADModel()
    seen = CLIENT.get_earnings_history("SYN01", limit=8)
    assert default_model.predict("SYN01", as_of, CLIENT).value == expected_pead(seen, as_of) == 0.0
