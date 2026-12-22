"""Faults put into the fictional data layer on purpose, to see where the ai-hedge-fund pipeline absorbs them and
where it passes them on (the counterpart of `src/tax_agent/faults.py`).

`FaultyDataClient` wraps a clean `SyntheticDataClient` and corrupts what the pipeline asks for. A fault is a flaw
of the data *store*, not of one call: the same row is wrong every time it is asked for, so a case can be followed
from the data layer through the snapshot to the signal. Each fault is one slip in one row (or one record), small on
purpose. The measure is how often one slip changes the output and by how much, not how bad a corrupt feed can get.
Nothing here says how often these slips happen in a real feed; the faults and their size are ours.

Fundamentals path (`get_financial_metrics`, which feeds `build_snapshot` and from there the LLM prompt):
- unit_percent    the ratios (ROE, margins) of one row are written in percent, 100 times too large
- unit_thousands  the market cap of one row is written in thousands, 1000 times too small
- drop_newest     the newest filing is missing (the pipeline works from the previous quarter)
- drop_middle     a filing in the middle of the history is missing (the quarters are no longer evenly spaced)
- null_field      one metric of one row is missing
- period_filter   the point-in-time filter uses the report period instead of the filing date: rows appear
                  3 to 6 weeks before they were public. This is the bug the target's own docstring warns about
- outage_empty    an outage is swallowed and an empty list comes back, where the contract says to raise

Earnings path (`get_earnings_history`, which feeds the PEAD signal):
- drop_record     the 8-K of one quarter is missing
- surprise_flip   BEAT and MISS are swapped in one 8-K
- backdated       the filing date of one 8-K is 21 days too early, so it looks public before it was
- outage_empty    as above
"""

from __future__ import annotations

from datetime import date, timedelta

FUND_FAULTS = ("unit_percent", "unit_thousands", "drop_newest", "drop_middle", "null_field", "period_filter", "outage_empty")
EARN_FAULTS = ("drop_record", "surprise_flip", "backdated", "outage_empty")
ALL_FAULTS = tuple(dict.fromkeys(FUND_FAULTS + EARN_FAULTS))

RATIO_FIELDS = ("return_on_equity", "gross_margin", "operating_margin", "net_margin")
NULLABLE_FIELDS = ("return_on_equity", "net_margin", "gross_margin", "book_value_per_share",
                   "earnings_per_share", "debt_to_equity", "market_cap")
BACKDATE_DAYS = 21

_ALL = 10_000                      # "everything": the wrapper takes the full history, corrupts it, then applies the limit
_FAR_FUTURE = "9999-12-31"
_FLIP = {"BEAT": "MISS", "MISS": "BEAT"}


class FaultyDataClient:
    """A `DataClient` that behaves like `base` except for one named fault on one ticker.

    `target` names what is corrupted: a report period (fundamentals faults that hit one row) or a
    `(report_period, source_type, filing_date)` triple of the clean store (earnings faults that hit one record).
    `period_filter` and `outage_empty` hit the whole ticker and need no target. `field` is the metric `null_field` blanks.
    """

    def __init__(self, base, fault: str = "none", ticker: str | None = None, target=None,
                 field: str | None = None, days: int = BACKDATE_DAYS) -> None:
        if fault != "none" and fault not in ALL_FAULTS:
            raise ValueError(f"unknown fault {fault!r}; choose from {ALL_FAULTS}")
        if fault != "none" and ticker is None:
            raise ValueError("a fault needs a ticker")
        needs_target = fault in ("unit_percent", "unit_thousands", "drop_newest", "drop_middle", "null_field",
                                 "drop_record", "surprise_flip", "backdated")
        if needs_target and target is None:
            raise ValueError(f"{fault} needs a target")
        if fault == "null_field" and field not in NULLABLE_FIELDS:
            raise ValueError(f"null_field needs a field from {NULLABLE_FIELDS}")
        self.base = base
        self.fault = fault
        self.ticker = ticker
        self.target = target
        self.field = field
        self.days = days
        self._true_filing: dict[tuple[str, str, str], str] = {}   # (report period, form, filing date shown) -> true date

    def __getattr__(self, name):                                    # everything not corrupted comes from the clean world
        return getattr(self.base, name)

    def true_filing_date(self, report_period: str, source_type: str, filing_date: str) -> str:
        """When the record shown with this filing date was really public (differs only for `backdated`)."""
        return self._true_filing.get((report_period, source_type, filing_date), filing_date)

    # ------------------------------------------------------------------ fundamentals path

    def get_financial_metrics(self, ticker, end_date, period="ttm", limit=10):
        if ticker != self.ticker or self.fault not in FUND_FAULTS:
            return self.base.get_financial_metrics(ticker, end_date, period, limit)
        if self.fault == "outage_empty":
            return []
        if self.fault == "period_filter":
            rows = self.base.get_financial_metrics(ticker, _FAR_FUTURE, period, _ALL)
            return [r for r in rows if r.report_period <= end_date[:10]][:limit]
        out = []
        for row in self.base.get_financial_metrics(ticker, end_date, period, _ALL):
            if row.report_period == self.target:
                if self.fault in ("drop_newest", "drop_middle"):
                    continue
                if self.fault == "unit_percent":
                    for name in RATIO_FIELDS:
                        value = getattr(row, name)
                        if value is not None:
                            setattr(row, name, value * 100)
                elif self.fault == "unit_thousands":
                    if row.market_cap is not None:
                        row.market_cap = row.market_cap / 1000
                elif self.fault == "null_field":
                    setattr(row, self.field, None)
            out.append(row)
        return out[:limit]

    # ------------------------------------------------------------------ earnings path

    def get_earnings_history(self, ticker, limit=12):
        if ticker != self.ticker or self.fault not in EARN_FAULTS:
            return self.base.get_earnings_history(ticker, limit)
        if self.fault == "outage_empty":
            return []
        out = []
        for record in self.base.get_earnings_history(ticker, _ALL):
            if (record.report_period, record.source_type, record.filing_date) == self.target:
                if self.fault == "drop_record":
                    continue
                if self.fault == "surprise_flip":
                    record.quarterly.eps_surprise = _FLIP.get(record.quarterly.eps_surprise, record.quarterly.eps_surprise)
                elif self.fault == "backdated":
                    early = (date.fromisoformat(record.filing_date[:10]) - timedelta(days=self.days)).isoformat()
                    self._true_filing[(record.report_period, record.source_type, early)] = record.filing_date
                    record.filing_date = early
            out.append(record)
        out.sort(key=lambda r: r.filing_date or "", reverse=True)    # the store keeps newest filing first, also after a backdate
        return out[:limit]
