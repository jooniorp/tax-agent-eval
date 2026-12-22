"""The row checks: each must fire on the slip it is meant for, stay quiet on clean data, and keep its thresholds."""

from datetime import date, timedelta

import pytest

pytest.importorskip("hedge_fund")

from aihf_eval import fault_eval as fe  # noqa: E402
from aihf_eval import validate as v  # noqa: E402
from aihf_eval.faults import ALL_FAULTS, FaultyDataClient  # noqa: E402
from aihf_eval.synthetic import TICKERS, SyntheticDataClient  # noqa: E402

CLEAN = SyntheticDataClient(seed=0)
T = "SYN01"                                  # a company without natural missing prints
AS_OF = "2025-08-25"
ROWS = CLEAN.get_financial_metrics(T, AS_OF, limit=20)


def checks(flags):
    return {f.check for f in flags}


def test_the_thresholds_are_the_ones_fixed_before_measuring_and_are_not_tuned():
    assert (v.JUMP_FACTOR, v.FRACTION_FLOOR, v.MIN_OTHERS, v.STALE_DAYS, v.GAP_DAYS, v.NULL_SHARE, v.EPS_TOLERANCE) == (
        10.0, 0.05, 4, 136, 100, 0.9, 0.005)
    assert v.STALE_DAYS == 91 + 45                                       # a quarter plus the 10-Q deadline
    assert set(v.EXPECTED) == set(ALL_FAULTS) and all(c in v.CHECKS for cs in v.EXPECTED.values() for c in cs)


def test_clean_output_raises_nothing_for_companies_without_missing_prints():
    for ticker in TICKERS:
        if ticker == "SYN07":
            continue                                                   # its blanks are natural; see the false-alarm test
        day = date(2022, 1, 1)
        while day <= date(2025, 12, 31):
            rows = CLEAN.get_financial_metrics(ticker, day.isoformat(), limit=20)
            assert v.check_metrics(rows, day.isoformat()) == [], (ticker, day)
            day += timedelta(days=17)
        assert v.check_earnings(CLEAN.get_earnings_history(ticker, 500)) == []


def test_every_metrics_check_fires_on_its_fault():
    def flags(fault, as_of=AS_OF, **kw):
        client = FaultyDataClient(CLEAN, fault, T, **kw)
        return v.check_metrics(client.get_financial_metrics(T, as_of, limit=20), as_of)

    assert "unit_jump" in checks(flags("unit_percent", target=ROWS[5].report_period))
    assert "unit_jump" in checks(flags("unit_thousands", target=ROWS[5].report_period))
    assert "gap" in checks(flags("drop_middle", target=ROWS[5].report_period))
    assert "new_blank" in checks(flags("null_field", target=ROWS[5].report_period, field="net_margin"))
    assert flags("drop_newest", target=ROWS[0].report_period, as_of=ROWS[0].filing_date) == []      # fresh enough: nothing to see yet
    late = (date.fromisoformat(ROWS[0].report_period) + timedelta(days=60)).isoformat()
    assert "stale" in checks(flags("drop_newest", target=ROWS[0].report_period, as_of=late))
    day = (date.fromisoformat(ROWS[2].report_period) + timedelta(days=5)).isoformat()                # before the row was filed
    assert "future_filing" in checks(flags("period_filter", as_of=day))
    assert checks(flags("outage_empty")) == {"empty_history"}


def test_an_empty_answer_is_only_suspicious_for_a_company_the_data_layer_knows():
    assert checks(v.check_metrics([], AS_OF, company_known=True)) == {"empty_history"}
    assert v.check_metrics([], AS_OF, company_known=False) == []
    assert checks(v.check_earnings([], company_known=True)) == {"empty_history"}
    assert v.check_earnings([], company_known=False) == []


def test_ratios_are_only_checked_upwards_and_only_away_from_zero():
    rows = [r.model_copy() for r in ROWS]
    rows[3].net_margin = rows[3].net_margin / 20                          # a margin that shrank: normal noise, not a unit slip
    assert "unit_jump" not in checks(v.check_metrics(rows, AS_OF))
    rows = [r.model_copy() for r in ROWS]
    rows[3].market_cap = rows[3].market_cap / 20                          # a level checked both ways
    assert "unit_jump" in checks(v.check_metrics(rows, AS_OF))
    near_zero = [r.model_copy() for r in ROWS]
    for r in near_zero:
        r.return_on_equity = 0.01
    near_zero[3].return_on_equity = 1.0                                   # 100x, but the median is under the floor: skipped
    assert "unit_jump" not in checks(v.check_metrics(near_zero, AS_OF))


def test_filed_before_the_period_ended_is_impossible():
    rows = [r.model_copy() for r in ROWS]
    rows[2].filing_date = (date.fromisoformat(rows[2].report_period) - timedelta(days=3)).isoformat()
    assert "filed_before_period" in checks(v.check_metrics(rows, AS_OF))


def test_the_synthetic_eps_numbers_agree_with_every_label_and_a_flipped_label_is_caught():
    for ticker in TICKERS:
        for record in CLEAN.get_earnings_history(ticker, 500):
            q = record.quarterly
            gap = q.earnings_per_share - q.estimated_earnings_per_share
            assert (q.eps_surprise == "BEAT") == (gap > 0) and (q.eps_surprise == "MISS") == (gap < 0)
    records = FaultyDataClient(CLEAN, "surprise_flip", T, target=_beat_key()).get_earnings_history(T, 500)
    assert checks(v.check_earnings(records)) == {"surprise_mismatch"}


def _beat_key():
    r = next(r for r in CLEAN.get_earnings_history(T, 500) if r.source_type == "8-K" and r.quarterly.eps_surprise == "BEAT" and r.filing_date)
    return (r.report_period, r.source_type, r.filing_date)


def test_a_backdate_is_seen_only_when_it_crosses_the_end_of_the_period_and_a_dropped_record_never():
    recs = CLEAN.get_earnings_history(T, 500)
    eight_k = [r for r in recs if r.source_type == "8-K" and r.quarterly.eps_surprise in ("BEAT", "MISS") and r.filing_date]
    seen = silent = 0
    for r in eight_k:
        key = (r.report_period, r.source_type, r.filing_date)
        flagged = bool(v.check_earnings(FaultyDataClient(CLEAN, "backdated", T, target=key).get_earnings_history(T, 500)))
        lag = (date.fromisoformat(r.filing_date) - date.fromisoformat(r.report_period)).days
        assert flagged == (lag < 21)
        seen += flagged
        silent += not flagged
        assert v.check_earnings(FaultyDataClient(CLEAN, "drop_record", T, target=key).get_earnings_history(T, 500)) == []
    assert silent > 0


# ------------------------------------------------------------------ in the measurement

def test_the_checks_notice_what_is_visible_in_the_output_and_miss_what_looks_like_normal_data():
    def noticed(fault, run, tickers=TICKERS, seeds=range(4)):
        outs = [run(CLEAN, fault, t, s) for t in tickers for s in seeds]
        outs = [o for o in outs if o is not None]
        return outs, sum(o.noticed for o in outs) / len(outs)

    for fault in ("unit_percent", "unit_thousands", "period_filter", "outage_empty"):
        assert noticed(fault, fe.run_fund_case)[1] == 1.0, fault
    assert noticed("drop_middle", fe.run_fund_case)[1] >= 0.9
    assert noticed("drop_newest", fe.run_fund_case)[1] >= 0.8
    assert noticed("null_field", fe.run_fund_case, tickers=[t for t in TICKERS if t != "SYN07"])[1] == 1.0
    assert noticed("surprise_flip", fe.run_earn_case)[1] == 1.0
    assert noticed("outage_empty", fe.run_earn_case, seeds=range(1))[1] == 1.0
    assert noticed("drop_record", fe.run_earn_case)[1] == 0.0               # nothing left in the history to see
    backdated = noticed("backdated", fe.run_earn_case)[1]
    assert 0 < backdated < 0.5                                              # only the ones that crossed the end of the period


def test_false_alarms_on_clean_output_come_only_from_the_company_with_natural_blanks():
    alarms = fe.false_alarms(step_days=30)
    assert alarms["earn_flagged"] == 0
    assert set(alarms["fund_by_check"]) <= {"new_blank"}
    assert alarms["fund_flagged"] / alarms["fund_checked"] < 0.05


def test_the_reports_show_detection_and_false_alarms():
    alarms = fe.false_alarms(step_days=60)
    fund = fe.format_fund_report(fe.evaluate_fundamentals(seeds=1, faults=("unit_percent",)), ("unit_percent",), alarms)
    earn = fe.format_earn_report([o for o in (fe.run_earn_case(CLEAN, "surprise_flip", t, 0) for t in TICKERS) if o], ("surprise_flip",), alarms)
    assert "감지" in fund and "조용한 오류" in fund and "오탐" in fund
    assert "감지" in earn and "조용한 오류" in earn and "오탐" in earn
