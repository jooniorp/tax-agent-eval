"""The measurement itself: cases must be placed where the fault applies, the outcomes must follow from the faults,
and the shortcut used to follow PEAD (only the days after a filing) must agree with following every day."""

import sys
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

pytest.importorskip("hedge_fund")

from hedge_fund.features.snapshot import build_snapshot  # noqa: E402

from aihf_eval import env, fault_eval as fe  # noqa: E402
from aihf_eval.faults import EARN_FAULTS, FUND_FAULTS, FaultyDataClient  # noqa: E402
from aihf_eval.synthetic import TICKERS, SyntheticDataClient  # noqa: E402
from aihf_eval.truth import qualifying_events  # noqa: E402

CLEAN = SyntheticDataClient(seed=0)
SEEDS = range(4)


def fund_outcomes(fault):
    outs = [fe.run_fund_case(CLEAN, fault, t, s) for t in TICKERS for s in SEEDS]
    assert all(o is not None for o in outs), f"{fault}: some case found no place"
    return outs


# ------------------------------------------------------------------ fundamentals path

@pytest.mark.parametrize("fault", FUND_FAULTS)
def test_every_case_is_placed_on_a_day_where_the_fault_reaches_the_data(fault):
    for ticker in TICKERS:
        store = CLEAN.get_financial_metrics(ticker, "9999-12-31", limit=10_000)
        for seed in SEEDS:
            case = fe.fund_case(fault, ticker, seed, store)
            assert case == fe.fund_case(fault, ticker, seed, store)                     # deterministic
            assert case is not None and fe.GRID_START.isoformat() <= case.as_of <= fe.GRID_END.isoformat()
            clean_rows = CLEAN.get_financial_metrics(ticker, case.as_of, limit=fe.WINDOW)
            assert len(clean_rows) >= 4                                                 # the clean snapshot can be built
            periods = [r.report_period for r in clean_rows]
            if fault in ("unit_percent", "unit_thousands", "null_field"):
                assert case.target in periods
            if fault == "drop_newest":
                assert case.target == periods[0]
            if fault == "drop_middle":
                assert case.target in periods[1:]
            if fault == "period_filter":
                leaked = FaultyDataClient(CLEAN, fault, ticker).get_financial_metrics(ticker, case.as_of, "ttm", fe.WINDOW)
                assert len(leaked) == len(clean_rows) + 1 or len(leaked) == fe.WINDOW  # one row more than the clean world has


def test_the_clean_pipeline_through_the_wrapper_is_unchanged():
    client = FaultyDataClient(CLEAN)
    for ticker in TICKERS:
        assert build_snapshot(ticker, "2025-08-25", client).render() == build_snapshot(ticker, "2025-08-25", CLEAN).render()


def test_outage_is_loud_but_only_as_a_contract_violation_and_never_leaks():
    outs = fund_outcomes("outage_empty")
    assert {o.layer for o in outs} == {"loud"}
    assert all(o.contract == ("wrongly_empty",) and o.leaked == 0 for o in outs)


def test_period_filter_is_a_contract_violation_that_reaches_the_agent_and_changes_the_aggregates():
    outs = fund_outcomes("period_filter")
    assert all(o.contract == ("not_yet_public",) for o in outs)
    assert all(o.leaked >= 1 for o in outs)                                              # build_snapshot does not filter again
    assert all(o.layer == "aggregate" for o in outs)


@pytest.mark.parametrize("fault", ["unit_percent", "drop_newest", "drop_middle"])
def test_value_and_missing_row_faults_break_no_contract_but_reach_the_text(fault):
    outs = fund_outcomes(fault)
    assert all(o.contract == () and o.leaked == 0 for o in outs)
    assert all(o.reached for o in outs)
    assert any(o.error is not None and o.error > 0 for o in outs)


def test_unit_percent_hits_the_ratio_averages_and_not_the_levels():
    outs = fund_outcomes("unit_percent")
    assert all({"bvps_cagr", "debt_to_equity_latest", "market_cap_latest", "eps_growth_yoy"}.isdisjoint(o.changed) for o in outs)
    assert any("roe_avg" in o.changed for o in outs) and any("net_margin_avg" in o.changed for o in outs)


def test_unit_thousands_is_mostly_visible_only_in_the_table():
    outs = fund_outcomes("unit_thousands")
    assert {o.layer for o in outs} <= {"table_only", "aggregate"}
    assert all(o.changed in ((), ("market_cap_latest",)) for o in outs)
    assert any(o.layer == "table_only" for o in outs)


def test_evaluate_fundamentals_counts_cases_and_reports_every_fault():
    outs = fe.evaluate_fundamentals(seeds=2, faults=("unit_percent", "outage_empty"))
    assert len(outs) == 2 * len(TICKERS) * 2
    report = fe.format_fund_report(outs, ("unit_percent", "outage_empty"))
    assert "unit_percent" in report and "outage_empty" in report and "roe_avg" in report


# ------------------------------------------------------------------ earnings path

def earn_outcomes(fault, tickers=TICKERS, seeds=range(2)):
    outs = [fe.run_earn_case(CLEAN, fault, t, s) for t in tickers for s in seeds]
    return [o for o in outs if o is not None]


def test_earnings_cases_hit_only_the_8ks_that_decide_the_clean_signal_inside_the_grid():
    for ticker in TICKERS:
        records = CLEAN.get_earnings_history(ticker, 10_000)
        decisive = {(r.report_period, r.source_type, r.filing_date) for r in qualifying_events(records)}
        for seed in SEEDS:
            target = fe.earn_case("surprise_flip", ticker, seed, records)
            assert target in decisive and fe.GRID_START.isoformat() <= target[2] <= fe.GRID_END.isoformat()
            assert target == fe.earn_case("surprise_flip", ticker, seed, records)
    assert fe.earn_case("outage_empty", "SYN01", 0, []) == () and fe.earn_case("outage_empty", "SYN01", 1, []) is None


def test_surprise_flip_turns_longs_into_shorts_and_nothing_else():
    outs = earn_outcomes("surprise_flip")
    assert outs and all(o.flipped > 0 and o.lost == 0 and o.made_up == 0 and o.leak_days == 0 for o in outs)
    assert all(o.changed == o.flipped for o in outs)


def test_backdated_announcement_leaks_the_future_and_loses_the_real_signal():
    outs = earn_outcomes("backdated")
    assert outs and all(o.leak_days > 0 and o.made_up > 0 and o.lost > 0 and o.flipped == 0 for o in outs)


def test_drop_record_loses_the_signal_and_leaks_nothing():
    outs = earn_outcomes("drop_record")
    assert outs and all(o.lost > 0 and o.leak_days == 0 for o in outs)
    for o in outs:
        if o.made_up:                                        # a signal out of nothing needs another 8-K for the same quarter
            records = CLEAN.get_earnings_history(o.ticker, 10_000)
            events = {r.report_period: r for r in qualifying_events(records)}
            assert any(r.source_type == "8-K" and r.report_period in events and _key(r) not in
                       {_key(e) for e in events.values()} for r in records)


def _key(r):
    return (r.report_period, r.source_type, r.filing_date)


def test_an_outage_silences_the_signal_without_any_error():
    outs = earn_outcomes("outage_empty", seeds=range(2))
    assert len(outs) == len(TICKERS)                                 # one case per ticker
    assert all(o.changed == o.clean_days == o.lost > 0 and o.flipped == o.made_up == o.leak_days == 0 for o in outs)


@pytest.mark.parametrize("fault", EARN_FAULTS)
def test_following_only_the_days_after_a_filing_gives_the_same_numbers_as_following_every_day(fault):
    every_day = [fe.GRID_START + timedelta(days=d) for d in range((fe.GRID_END - fe.GRID_START).days + 1)]
    for ticker in ("SYN01", "SYN05"):
        quick = fe.run_earn_case(CLEAN, fault, ticker, 0)
        full = fe.run_earn_case(CLEAN, fault, ticker, 0, days=every_day)
        assert quick == full


def test_report_and_command_line():
    outs = earn_outcomes("backdated", tickers=TICKERS[:2], seeds=range(1))
    assert "backdated" in fe.format_earn_report(outs, ("backdated",))
    with pytest.raises(SystemExit):
        fe.main(["--faults", "no_such_fault"])


def test_main_prints_both_tables(capsys):
    fe.main(["--seeds", "1", "--faults", "unit_thousands,surprise_flip"])
    out = capsys.readouterr().out
    assert "[층1]" in out and "[층2]" in out and "unit_thousands" in out and "surprise_flip" in out and "비용 0" in out


# ------------------------------------------------------------------ set-up guards

def test_prepare_refuses_without_the_target_and_names_the_utf8_fix(monkeypatch):
    monkeypatch.delenv("AIHF_DIR")
    with pytest.raises(RuntimeError, match="AIHF_DIR"):
        env.prepare()
    monkeypatch.setattr(env, "sys", SimpleNamespace(flags=SimpleNamespace(utf8_mode=0), version_info=sys.version_info))
    monkeypatch.setattr(env.locale, "getpreferredencoding", lambda do_setlocale=True: "cp949")
    assert "PYTHONUTF8=1" in env.utf8_problem()
    monkeypatch.setattr(env.locale, "getpreferredencoding", lambda do_setlocale=True: "UTF-8")
    assert env.utf8_problem() is None
