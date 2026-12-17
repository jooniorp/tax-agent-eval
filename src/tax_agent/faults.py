"""Faults an export can contain, put in on purpose to see where the pipeline absorbs them and where it passes them on.

Each fault is one slip in one row of one user's transactions: a row that is missing, a payment counted
twice, an amount read in thousands of won instead of won, a cancellation that was never applied, a row from
the year before. That is small on purpose. The measure is how often a single slip changes the answer and by
how much, not how bad a corrupt export can get. Nothing here says how often these slips happen in a real
export: the faults and their size are chosen by us (see docs/decisions.md, 2026-12-17).

Two choices that make the numbers readable:
- the fault hits a row that feeds the topic being measured (card, rent, medical). A slip in an unrelated row
  cannot change that deduction, which says nothing about the pipeline;
- the rows keep their true category, so the classifier is not part of this measurement (sim-eval and
  sim-agent measure it).

`inject` returns None when the user has nothing the fault could hit (no refund to leave unapplied, no rent).
"""
import random
from dataclasses import replace
from datetime import date

from tax_agent.transactions import TOPIC_CATEGORIES, Transaction

FAULTS = ("missing", "duplicate", "unit", "refund_unapplied", "out_of_year")


def _earlier_year(t: Transaction) -> str:
    d = date.fromisoformat(t.date)
    try:
        return d.replace(year=d.year - 1).isoformat()
    except ValueError:  # Feb 29 has no counterpart in the year before
        return d.replace(year=d.year - 1, day=28).isoformat()


def _targets(rows: list[Transaction], topic: str, year: int, refund: bool) -> list[int]:
    categories = TOPIC_CATEGORIES[topic]
    return [
        i for i, t in enumerate(rows)
        if t.year == year and t.category in categories and (t.amount < 0 if refund else t.amount > 0)
    ]


def inject(fault: str, rows: list[Transaction], topic: str, year: int, rng: random.Random) -> list[Transaction] | None:
    """The rows with exactly one `fault` in a row that feeds `topic`, or None when there is no such row.

    - missing: the row is gone
    - duplicate: the same payment appears twice
    - unit: the amount was written in thousands of won (divided by 1000, at least 1)
    - refund_unapplied: a cancellation row is gone, so the refunded payment still counts in full
    - out_of_year: a copy of the row dated one year earlier is in the export
    The input list is not changed.
    """
    if fault not in FAULTS:
        raise ValueError(f"fault must be one of {FAULTS}, got {fault!r}")
    if topic not in TOPIC_CATEGORIES:
        raise ValueError(f"topic must be one of {tuple(TOPIC_CATEGORIES)}, got {topic!r}")
    targets = _targets(rows, topic, year, refund=fault == "refund_unapplied")
    if not targets:
        return None
    i = rng.choice(targets)
    row = rows[i]
    if fault in ("missing", "refund_unapplied"):
        return rows[:i] + rows[i + 1:]
    if fault == "duplicate":
        return rows[:i + 1] + [row] + rows[i + 1:]
    if fault == "unit":
        return rows[:i] + [replace(row, amount=max(row.amount // 1000, 1))] + rows[i + 1:]
    return rows[:i + 1] + [replace(row, date=_earlier_year(row))] + rows[i + 1:]  # out_of_year
