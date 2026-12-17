"""Checks on an export's rows before anything is added up: what a person looking at the rows would notice.

Four checks. They are generic data-quality checks; none is tuned to an amount or a merchant of the
synthetic users, and the thresholds below were fixed before the first measurement (docs/decisions.md, 2026-12-17):
- duplicate: the same payment (date, amount, merchant, method) appears more than once; every copy after the
  first is flagged
- out_of_year: a row dated outside the tax year. The aggregation drops such a row without a word; this
  makes it visible
- amount_outlier: an amount more than 100 times above or below the median of the same user's rows in the same
  category (a unit slip such as thousands of won read as won). It needs at least 5 rows in the category to have a median
- recurring_gap: a payment that repeats once a month (same category, amount and method, in at least 6 months, all on
  about the same day of the month) with a month missing between its first and last month

What no check can see from the rows alone: a row that is missing from something that does not repeat, a
cancellation that was never exported, and the first or last month of a series (nothing in the export shows the
absence). Those are measured as misses, not hidden.

The checks only report. They never change the rows or the deduction. What to do with a flag is decided
elsewhere: `CheckedDataSource` hands the flags that concern a topic to the agent's tool as `data_warnings` (the
agent variant "checked", docs/decisions.md 2026-12-17, block 5). Dropping a flagged row or correcting an amount
was rejected: a repeated payment can be a real second purchase, so that would be a guess about the person's money.
"""
import statistics
from collections import defaultdict
from dataclasses import dataclass

from tax_agent.transactions import TOPIC_CATEGORIES, Transaction, TransactionDataSource

CHECKS = ("duplicate", "out_of_year", "amount_outlier", "recurring_gap")
MIN_CATEGORY_ROWS = 5
OUTLIER_FACTOR = 100
MIN_SERIES_MONTHS = 6
MAX_DAY_SPREAD = 5  # days between the earliest and the latest day of the month a series is paid on


@dataclass(frozen=True)
class Flag:
    check: str
    key: tuple  # what the flag is about: the row's fields, or the series and its missing month

    def __str__(self) -> str:
        return f"{self.check}: {' '.join(str(k) for k in self.key)}"

    @property
    def category(self) -> str:
        """The category of the row (or series) the flag is about."""
        return self.key[0] if self.check == "recurring_gap" else self.key[4]


def _row_key(t: Transaction) -> tuple:
    return (t.date, t.amount, t.merchant, t.method, t.category)


def _duplicates(rows: list[Transaction]) -> list[Flag]:
    seen: set[tuple] = set()
    flags = []
    for t in rows:
        identity = (t.date, t.amount, t.merchant, t.method)
        if identity in seen:
            flags.append(Flag("duplicate", _row_key(t)))
        seen.add(identity)
    return flags


def _amount_outliers(rows: list[Transaction]) -> list[Flag]:
    by_category: dict[str, list[Transaction]] = defaultdict(list)
    for t in rows:
        by_category[t.category].append(t)
    flags = []
    for group in by_category.values():
        if len(group) < MIN_CATEGORY_ROWS:
            continue
        median = statistics.median(t.amount for t in group)
        flags += [Flag("amount_outlier", _row_key(t)) for t in group
                  if t.amount * OUTLIER_FACTOR < median or t.amount > median * OUTLIER_FACTOR]
    return flags


def _recurring_gaps(rows: list[Transaction]) -> list[Flag]:
    series: dict[tuple, list[Transaction]] = defaultdict(list)
    for t in rows:
        series[(t.category, t.amount, t.method)].append(t)
    flags = []
    for key, group in series.items():
        months = [int(t.date[5:7]) for t in group]
        days = [int(t.date[8:10]) for t in group]
        if len(months) < MIN_SERIES_MONTHS or len(set(months)) != len(months) or max(days) - min(days) > MAX_DAY_SPREAD:
            continue  # too short, more than one a month, or not paid on a regular day: not a series
        flags += [Flag("recurring_gap", (*key, month)) for month in range(min(months), max(months) + 1) if month not in months]
    return flags


def check_rows(rows: list[Transaction], year: int) -> list[Flag]:
    """Everything the four checks notice in these rows, for the tax year `year`."""
    in_year = [t for t in rows if t.year == year and t.amount > 0]
    return [
        *_duplicates(rows),
        *(Flag("out_of_year", _row_key(t)) for t in rows if t.year != year),
        *_amount_outliers(in_year),
        *_recurring_gaps(in_year),
    ]


def describe(flag: Flag, year: int) -> str:
    """One sentence for a person or an agent: what looks wrong and what it may mean."""
    if flag.check == "recurring_gap":
        _, amount, method, month = flag.key
        return f"a monthly payment of {amount:,} KRW ({method}) has no row for month {month}, so a payment may be missing from the export"
    date, amount, merchant, method, _ = flag.key
    row = f"{merchant} {amount:,} KRW on {date} ({method})"
    if flag.check == "duplicate":
        return f"possible duplicate: {row} appears more than once in the export, so it may be counted twice"
    if flag.check == "out_of_year":
        return f"a row outside {year} is left out of the totals: {row}"
    return (f"unusual amount: {row} is more than {OUTLIER_FACTOR} times away from the usual amount of its category, "
            "which may be a unit mistake (for example thousands of won read as won)")


def topic_flags(rows: list[Transaction], year: int, topic: str) -> list[Flag]:
    """The flags that concern the rows feeding `topic` (card, rent or medical)."""
    return [f for f in check_rows(rows, year) if f.category in TOPIC_CATEGORIES[topic]]


class CheckedDataSource(TransactionDataSource):
    """`TransactionDataSource` that also says what the row checks noticed about a topic's rows.

    The numbers it returns are exactly those of the plain source: the warnings are extra information next to
    them, never a change to them."""

    def data_warnings(self, user_id: str, item: str, year: int) -> list[str]:
        self._check(user_id)
        return [describe(f, year) for f in topic_flags(self._transactions, year, item)]
