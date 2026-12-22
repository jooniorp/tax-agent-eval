"""Row checks for what the data layer hands to the ai-hedge-fund pipeline (the counterpart of `src/tax_agent/validate.py`).

The target has no such layer: it trusts the data client (block 2 measured what that costs). These checks look only at
what the client returned, the way a guard placed between the client and `build_snapshot` / `PEADModel` would, and never
at the clean world. Each check is meant for one kind of fault (`EXPECTED`); whether it fires is measured in fault_eval.

The thresholds were fixed BEFORE the first measurement, from the general nature of quarterly filings, and are not to be
tuned on the results (tuning them to the fictional world would measure our own world, docs/decisions.md 2026-12-17):
- JUMP_FACTOR 10: a value ten times the median of the other rows is a unit slip, not a quarter's noise. Ratios
  (fractions of 1) are only checked upwards and only when their median is at least FRACTION_FLOOR 0.05: near zero a
  margin changes sign and swings by large factors for real. Market cap and book value per share are checked both ways.
- STALE_DAYS 136: one quarter (91 days) plus the 45 days a 10-Q may take to be filed. A newest period older than that
  means the newest filing is missing. (A real feed needs an allowance for the longer 10-K deadline; the fictional world's
  filings all arrive within the 10-Q window.)
- GAP_DAYS 100: consecutive report periods are one quarter (90 to 92 days) apart; more than that is a missing quarter.
- NULL_SHARE 0.9: a metric that is blank in one row but present in at least 90% of the others (at least MIN_OTHERS of
  them) is a lost print, not a field the company never reports.
- surprise_mismatch compares the BEAT / MISS / MEET label with the actual and estimated EPS of the same record.

A check is not credit for a fault if the clean output already raised it, so `fault_eval` counts only flags that the
clean output at the same date did not have.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import date

JUMP_FACTOR = 10.0
FRACTION_FLOOR = 0.05
MIN_OTHERS = 4
STALE_DAYS = 136
GAP_DAYS = 100
NULL_SHARE = 0.9
EPS_TOLERANCE = 0.005

FRACTION_FIELDS = ("return_on_equity", "gross_margin", "operating_margin", "net_margin")
LEVEL_FIELDS = ("market_cap", "book_value_per_share")
BLANK_FIELDS = ("market_cap", "price_to_earnings_ratio", "return_on_equity", "gross_margin", "operating_margin",
                "net_margin", "debt_to_equity", "current_ratio", "revenue_growth", "earnings_per_share",
                "book_value_per_share", "free_cash_flow_per_share")

CHECKS = ("future_filing", "filed_before_period", "empty_history", "stale", "gap", "unit_jump", "new_blank", "surprise_mismatch")

# Which check is meant to notice which fault. A dropped 8-K leaves nothing to see: a quarter with only a 10-Q is normal.
EXPECTED: dict[str, tuple[str, ...]] = {
    "unit_percent": ("unit_jump",),
    "unit_thousands": ("unit_jump",),
    "drop_newest": ("stale",),
    "drop_middle": ("gap",),
    "null_field": ("new_blank",),
    "period_filter": ("future_filing",),
    "outage_empty": ("empty_history",),
    "drop_record": (),
    "surprise_flip": ("surprise_mismatch",),
    "backdated": ("filed_before_period",),
}


@dataclass(frozen=True)
class Flag:
    check: str
    where: str            # report period (or record) the flag is about; "" for the whole result
    detail: str = ""


def _day(text: str) -> date:
    return date.fromisoformat(text[:10])


def check_metrics(rows, as_of: str, company_known: bool = True) -> list[Flag]:
    """Flags for the financial-metrics rows (newest first) that came back for `as_of`.

    `company_known` says the data layer knows the company at all (it has company facts), which is what makes an empty
    answer suspicious instead of "nothing filed yet".
    """
    flags: list[Flag] = []
    if not rows:
        return [Flag("empty_history", "", "no filed period although the company is known")] if company_known else []
    today = _day(as_of)

    for r in rows:
        if r.filing_date and _day(r.filing_date) > today:
            flags.append(Flag("future_filing", r.report_period, f"filed {r.filing_date[:10]}, after {as_of[:10]}"))
        if r.filing_date and r.filing_date[:10] < r.report_period[:10]:
            flags.append(Flag("filed_before_period", r.report_period, f"filed {r.filing_date[:10]}"))

    if (today - _day(rows[0].report_period)).days > STALE_DAYS:
        flags.append(Flag("stale", rows[0].report_period, f"newest period is {(today - _day(rows[0].report_period)).days} days old"))

    ordered = sorted(rows, key=lambda r: r.report_period)
    for older, newer in zip(ordered, ordered[1:]):
        if (_day(newer.report_period) - _day(older.report_period)).days > GAP_DAYS:
            flags.append(Flag("gap", newer.report_period, f"{(_day(newer.report_period) - _day(older.report_period)).days} days after {older.report_period}"))

    for field in FRACTION_FIELDS + LEVEL_FIELDS:
        for r in rows:
            value = getattr(r, field)
            others = [abs(getattr(o, field)) for o in rows if o is not r and getattr(o, field) is not None]
            if value is None or len(others) < MIN_OTHERS:
                continue
            median = statistics.median(others)
            if median <= 0 or (field in FRACTION_FIELDS and median < FRACTION_FLOOR):
                continue
            if abs(value) > JUMP_FACTOR * median or (field in LEVEL_FIELDS and abs(value) < median / JUMP_FACTOR):
                flags.append(Flag("unit_jump", r.report_period, f"{field} {value:g} against a median of {median:g}"))

    for field in BLANK_FIELDS:
        for r in rows:
            if getattr(r, field) is not None:
                continue
            others = [o for o in rows if o is not r]
            present = sum(getattr(o, field) is not None for o in others)
            if len(others) >= MIN_OTHERS and present / len(others) >= NULL_SHARE:
                flags.append(Flag("new_blank", r.report_period, field))
    return flags


def check_earnings(records, company_known: bool = True) -> list[Flag]:
    """Flags for an earnings history (any order)."""
    if not records:
        return [Flag("empty_history", "", "no earnings record although the company is known")] if company_known else []
    flags: list[Flag] = []
    for r in records:
        where = f"{r.report_period} {r.source_type}"
        if r.filing_date and r.filing_date[:10] < r.report_period[:10]:
            flags.append(Flag("filed_before_period", where, f"filed {r.filing_date[:10]}"))
        q = r.quarterly
        if q is not None and q.earnings_per_share is not None and q.estimated_earnings_per_share is not None and q.eps_surprise:
            gap = q.earnings_per_share - q.estimated_earnings_per_share
            implied = "BEAT" if gap > EPS_TOLERANCE else "MISS" if gap < -EPS_TOLERANCE else "MEET"
            if implied != q.eps_surprise:
                flags.append(Flag("surprise_mismatch", where, f"label {q.eps_surprise}, numbers say {implied}"))
    return flags
