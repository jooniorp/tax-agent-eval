"""The fictional data provider must honour the DataClient contract, or nothing measured on it means anything."""

from datetime import date, timedelta

import pytest

pytest.importorskip("hedge_fund")

from hedge_fund.data.protocol import DataClient  # noqa: E402

from aihf_eval.synthetic import QUARTERS, TICKERS, SyntheticDataClient  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return SyntheticDataClient(seed=0)


def test_it_satisfies_the_target_protocol_and_every_ticker_is_obviously_fake(client):
    assert isinstance(client, DataClient)
    assert all(t.startswith("SYN") for t in TICKERS)
    assert client.get_company_facts("SYN01").name.startswith("Synthetic Company")


def test_same_seed_gives_the_same_world_and_another_seed_a_different_one():
    a, b, c = SyntheticDataClient(seed=1), SyntheticDataClient(seed=1), SyntheticDataClient(seed=2)
    rows = lambda cl: [m.model_dump() for m in cl.get_financial_metrics("SYN01", "2026-06-30", limit=50)]
    recs = lambda cl: [r.model_dump() for r in cl.get_earnings_history("SYN01", limit=500)]
    assert rows(a) == rows(b) and recs(a) == recs(b)
    assert rows(a) != rows(c) and recs(a) != recs(c)


def test_metrics_are_point_in_time_by_filing_date_newest_first(client):
    everything = client.get_financial_metrics("SYN01", "2026-12-31", limit=100)
    assert len(everything) == QUARTERS
    assert [r.report_period for r in everything] == sorted((r.report_period for r in everything), reverse=True)
    for row in everything:
        filed = date.fromisoformat(row.filing_date)
        period_end = date.fromisoformat(row.report_period)
        assert timedelta(days=35) <= filed - period_end <= timedelta(days=44)
        # the day before the filing the row is invisible, even though its report period ended weeks earlier
        before = client.get_financial_metrics("SYN01", (filed - timedelta(days=1)).isoformat(), limit=100)
        assert row.report_period not in {r.report_period for r in before}
        on_the_day = client.get_financial_metrics("SYN01", row.filing_date, limit=100)
        assert row.report_period in {r.report_period for r in on_the_day}


def test_limit_period_and_unknown_ticker(client):
    assert len(client.get_financial_metrics("SYN01", "2026-12-31", limit=3)) == 3
    assert client.get_financial_metrics("SYN01", "2026-12-31", period="annual") == []      # only ttm exists
    assert client.get_financial_metrics("NOPE", "2026-12-31") == []                          # no data, not an error
    assert client.get_company_facts("NOPE") is None
    assert client.get_market_cap("SYN01", "2019-01-01") is None                              # nothing filed yet


def test_callers_cannot_corrupt_the_store(client):
    client.get_financial_metrics("SYN01", "2026-12-31")[0].market_cap = -1
    client.get_earnings_history("SYN01")[0].quarterly.eps_surprise = "CORRUPTED"
    assert client.get_financial_metrics("SYN01", "2026-12-31")[0].market_cap != -1
    assert client.get_earnings_history("SYN01")[0].quarterly.eps_surprise != "CORRUPTED"


def test_the_world_contains_the_pead_traps(client):
    records = [r for t in TICKERS for r in client.get_earnings_history(t, limit=500)]
    eight_k = [r for r in records if r.source_type == "8-K" and r.filing_date]
    late = [r for r in eight_k if (date.fromisoformat(r.filing_date) - date.fromisoformat(r.report_period)).days >= 45]
    assert late, "no retrospective 8-K"
    per_quarter = {}
    for r in eight_k:
        per_quarter.setdefault((r.ticker, r.report_period), []).append(r)
    assert any(len(v) > 1 for v in per_quarter.values()), "no duplicate 8-K"
    assert any(r.filing_date is None for r in records), "no record without a filing date"
    quarters_with_8k = {k for k in per_quarter}
    all_quarters = {(r.ticker, r.report_period) for r in records}
    assert all_quarters - quarters_with_8k, "no quarter with only a 10-Q"
    assert {r.quarterly.eps_surprise for r in records} >= {"BEAT", "MISS", "MEET"}


def test_the_world_contains_missing_prints_and_a_loss_making_company(client):
    sparse = client.get_financial_metrics("SYN07", "2026-12-31", limit=100)
    assert any(r.gross_margin is None for r in sparse) and any(r.gross_margin is not None for r in sparse)
    loss = client.get_financial_metrics("SYN08", "2026-12-31", limit=100)
    assert min(r.earnings_per_share for r in loss) <= 0 < max(r.earnings_per_share for r in loss)


def test_the_screener_is_not_pretended_to_exist(client):
    with pytest.raises(NotImplementedError):
        client.screen("2025-01-01", [])
    with pytest.raises(NotImplementedError):
        client.screener_fields()
