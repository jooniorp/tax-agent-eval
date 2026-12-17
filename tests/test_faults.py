import random
from collections import Counter

import pytest

from tax_agent.faults import FAULTS, TOPIC_CATEGORIES, inject
from tax_agent.simulation import simulate_user

YEAR = 2025


def find_user(predicate):
    return next(u for u in (simulate_user(s) for s in range(200)) if predicate(u))


def diff(before, after):
    """(rows added, rows removed) as multisets."""
    b, a = Counter(before), Counter(after)
    return list((a - b).elements()), list((b - a).elements())


def rng():
    return random.Random(0)


USER = find_user(lambda u: any(t.amount < 0 and t.category == "general" for t in u.transactions)
                 and any(t.category == "rent" for t in u.transactions))


def test_missing_removes_one_row_and_a_refund_left_unapplied_removes_one_cancellation():
    added, removed = diff(USER.transactions, inject("missing", USER.transactions, "card", YEAR, rng()))
    assert not added and len(removed) == 1 and removed[0].amount > 0
    added, removed = diff(USER.transactions, inject("refund_unapplied", USER.transactions, "card", YEAR, rng()))
    assert not added and len(removed) == 1 and removed[0].amount < 0


def test_duplicate_adds_a_copy_of_one_payment():
    rows = inject("duplicate", USER.transactions, "card", YEAR, rng())
    added, removed = diff(USER.transactions, rows)
    assert not removed and len(added) == 1 and added[0] in USER.transactions and added[0].amount > 0


def test_unit_error_divides_one_amount_by_a_thousand():
    rows = inject("unit", USER.transactions, "card", YEAR, rng())
    assert len(rows) == len(USER.transactions)
    added, removed = diff(USER.transactions, rows)
    assert len(added) == len(removed) == 1
    assert added[0].amount == max(removed[0].amount // 1000, 1) and added[0].merchant == removed[0].merchant


def test_a_row_from_the_year_before_is_added_with_the_same_amount():
    rows = inject("out_of_year", USER.transactions, "card", YEAR, rng())
    added, removed = diff(USER.transactions, rows)
    assert not removed and len(added) == 1 and added[0].year == YEAR - 1


@pytest.mark.parametrize("fault", [f for f in FAULTS if f != "refund_unapplied"])
@pytest.mark.parametrize("topic", TOPIC_CATEGORIES)
def test_the_fault_hits_a_row_that_feeds_the_topic(fault, topic):
    user = find_user(lambda u: any(t.category in TOPIC_CATEGORIES[topic] for t in u.transactions))
    rows = inject(fault, user.transactions, topic, YEAR, rng())
    added, removed = diff(user.transactions, rows)
    assert (added or removed) and all(t.category in TOPIC_CATEGORIES[topic] for t in added + removed)


def test_nothing_to_hit_gives_none():
    no_rent = find_user(lambda u: not any(t.category == "rent" for t in u.transactions))
    assert inject("missing", no_rent.transactions, "rent", YEAR, rng()) is None
    assert inject("refund_unapplied", USER.transactions, "rent", YEAR, rng()) is None  # rent is never refunded here


def test_the_input_is_not_changed_and_the_same_seed_gives_the_same_rows():
    before = list(USER.transactions)
    first = inject("duplicate", USER.transactions, "card", YEAR, random.Random("x"))
    second = inject("duplicate", USER.transactions, "card", YEAR, random.Random("x"))
    assert USER.transactions == before and first == second


def test_an_unknown_fault_or_topic_is_refused():
    with pytest.raises(ValueError):
        inject("typo", USER.transactions, "card", YEAR, rng())
    with pytest.raises(ValueError):
        inject("missing", USER.transactions, "donation", YEAR, rng())
