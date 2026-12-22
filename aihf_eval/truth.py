"""Independent recomputation of what the pipeline should produce, from the documented definitions.

This is the ground truth of the ai-hedge-fund test bed, the counterpart of the rule-based deduction calculator in the
tax agent. It is written from the definitions in the target's docstrings and field comments
(features/snapshot.py, signals/pead.py), not by calling or copying its functions. The truth is always computed
from the CLEAN data; the pipeline is then run on faulty data and compared against it. On clean data the two must
agree. A disagreement there means either that this file misreads a definition or that the target has a bug, and
it is recorded either way.
"""

from __future__ import annotations

from datetime import date

PEAD_RETROSPECTIVE_DAYS = 45                     # an 8-K filed this long after the quarter end is a restatement
PEAD_SIGNAL_WINDOW_DAYS = 4                      # a surprise stays a signal this many days after it was filed
_FORM_RANK = {"8-K": 0, "10-Q": 1, "10-K": 2, "20-F": 3}
MIN_PERIODS = 4                                  # fewer filed periods than this: no snapshot

AGGREGATES = ("roe_avg", "net_margin_avg", "gross_margin_trend", "bvps_cagr", "debt_to_equity_latest",
              "market_cap_latest", "eps_growth_yoy")


def _present(values):
    return [v for v in values if v is not None]


def expected_aggregates(metrics) -> dict[str, float | None] | None:
    """The derived fields of a fundamentals snapshot, from `metrics` (newest filed period first).

    Returns None when there are fewer than MIN_PERIODS rows (the pipeline refuses to build a snapshot then).
    Averages, the trend and the growth rate are over the prints that exist; a missing print is skipped, not zero.
    Results are rounded to 4 decimals, as the target does.
    """
    if len(metrics) < MIN_PERIODS:
        return None

    roe = _present(m.return_on_equity for m in metrics)
    net = _present(m.net_margin for m in metrics)
    gross = _present(m.gross_margin for m in metrics)
    bvps = _present(m.book_value_per_share for m in metrics)

    trend = round(gross[0] - gross[-1], 4) if len(gross) >= 2 else None

    cagr = None
    if len(bvps) >= 2 and bvps[0] > 0 and bvps[-1] > 0:
        years = (len(bvps) - 1) / 4                                  # the rows are one quarter apart
        cagr = round((bvps[0] / bvps[-1]) ** (1 / years) - 1, 4)

    yoy = None
    if len(metrics) >= 5:                                            # t-0 against t-4, by position
        now, year_ago = metrics[0].earnings_per_share, metrics[4].earnings_per_share
        if now is not None and year_ago is not None and year_ago > 0:
            yoy = round(now / year_ago - 1, 4)

    return {
        "roe_avg": round(sum(roe) / len(roe), 4) if roe else None,
        "net_margin_avg": round(sum(net) / len(net), 4) if net else None,
        "gross_margin_trend": trend,
        "bvps_cagr": cagr,
        "debt_to_equity_latest": metrics[0].debt_to_equity,
        "market_cap_latest": metrics[0].market_cap,
        "eps_growth_yoy": yoy,
    }


def mismatches(snapshot, expected: dict[str, float | None], tolerance: float = 1e-9) -> dict[str, tuple]:
    """Fields where the pipeline's snapshot differs from the truth: {field: (pipeline value, truth)}."""
    out = {}
    for field in AGGREGATES:
        got, want = getattr(snapshot, field), expected[field]
        if (got is None) != (want is None) or (got is not None and abs(got - want) > tolerance):
            out[field] = (got, want)
    return out


def _day(text: str) -> date:
    return date.fromisoformat(text[:10])


def qualifying_events(records, *, announcement_only: bool = True) -> list:
    """The records that can decide the PEAD signal: per quarter the best BEAT/MISS filing, from `records` (any order).

    A record counts when it has a filing date and quarterly numbers, its EPS surprise is BEAT or MISS, it is an
    8-K (unless `announcement_only` is off), and it was filed less than PEAD_RETROSPECTIVE_DAYS after its quarter
    ended. Per quarter the best form wins (8-K before 10-Q before 10-K) and, within a form, the earliest filing.
    """
    best: dict[str, tuple[tuple[int, str], object]] = {}             # quarter -> ((form rank, filing date), record)
    for r in records:
        if not r.filing_date or r.quarterly is None:
            continue
        if r.quarterly.eps_surprise not in ("BEAT", "MISS"):
            continue
        if announcement_only and r.source_type != "8-K":
            continue
        if (_day(r.filing_date) - _day(r.report_period)).days >= PEAD_RETROSPECTIVE_DAYS:
            continue
        candidate = (_FORM_RANK.get(r.source_type, 99), r.filing_date)
        if r.report_period not in best or candidate < best[r.report_period][0]:
            best[r.report_period] = (candidate, r)
    return [r for _, r in best.values()]


def expected_pead(records, as_of: str, *, window_days: int = PEAD_SIGNAL_WINDOW_DAYS, announcement_only: bool = True) -> float:
    """The PEAD (post-earnings-announcement drift) conviction on `as_of`: +1 after a beat, -1 after a miss, else 0.

    `records` is the earnings history the data layer returned (any order). Only events (see `qualifying_events`)
    filed on or before `as_of` count, the newest one is used, and only if it was filed at most `window_days` before
    `as_of`.
    """
    today = _day(as_of)
    known = [r for r in qualifying_events(records, announcement_only=announcement_only) if _day(r.filing_date) <= today]
    if not known:
        return 0.0
    latest = max(known, key=lambda r: r.filing_date)
    if (today - _day(latest.filing_date)).days > window_days:
        return 0.0
    return 1.0 if latest.quarterly.eps_surprise == "BEAT" else -1.0
