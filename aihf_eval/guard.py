"""The row checks of `validate.py`, put between the data layer and the agents (milestone 14).

Until now the checks only reported. `GuardedDataClient` acts on what they report, in one of two ways, both decided
before the first measurement (docs/decisions.md 2026-12-22):

- block   any flag on a company hides all of its rows. The target then refuses by itself (`InsufficientData`), so its
          LLM agents abstain and the name leaves their part of the book.
- repair  a flag that names a row takes out only what it names: a row that is not public yet, or filed before its own
          period ended, is dropped; a value that jumped by a unit is blanked. When the newest row is too old or nothing
          came back there is nothing to repair with, and the company is blocked. A quarter missing further back
          and a blank cell leave the newest row intact, so those rows pass.

The guard sees only what the client returned, never the clean data. The thresholds are those of `validate.py`, unchanged.
Only the fundamentals path is guarded; the earnings history passes through.
"""

from __future__ import annotations

from aihf_eval.validate import Flag, check_metrics

ACTIONS = ("block", "repair")
DROP_ROW = ("future_filing", "filed_before_period")
NOTHING_TO_REPAIR = ("stale", "empty_history")


class GuardedDataClient:
    """`base`, with the fundamentals of a flagged company blocked or repaired."""

    def __init__(self, base, action: str) -> None:
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action!r}; choose from {ACTIONS}")
        self.base = base
        self.action = action

    def __getattr__(self, name):
        return getattr(self.base, name)

    def flags(self, ticker: str, end_date: str, period: str = "ttm", limit: int = 10) -> list[Flag]:
        """What the checks say about the rows `base` returns for this question."""
        return self._check(ticker, end_date, self.base.get_financial_metrics(ticker, end_date, period, limit))

    def _check(self, ticker: str, end_date: str, rows) -> list[Flag]:
        return check_metrics(rows, end_date, company_known=self.base.get_company_facts(ticker) is not None)

    def get_financial_metrics(self, ticker: str, end_date: str, period: str = "ttm", limit: int = 10):
        rows = self.base.get_financial_metrics(ticker, end_date, period, limit)
        flags = self._check(ticker, end_date, rows)
        if not flags:
            return rows
        if self.action == "block":
            return []
        dropped = {f.where for f in flags if f.check in DROP_ROW}
        if dropped:                                                 # ask for as many older rows as were taken out
            rows = self.base.get_financial_metrics(ticker, end_date, period, limit + len(dropped))
        kept = [r.model_copy() for r in rows if r.report_period not in dropped]
        by_period = {r.report_period: r for r in kept}
        for flag in flags:
            if flag.check == "unit_jump" and flag.where in by_period:
                setattr(by_period[flag.where], flag.detail.split()[0], None)       # the detail starts with the field's name
        # Dropping rows can uncover an old newest row, so the last question is asked of what is left.
        if any(f.check in NOTHING_TO_REPAIR for f in self._check(ticker, end_date, kept)):
            return []
        return kept
