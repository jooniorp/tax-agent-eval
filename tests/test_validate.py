import pytest

from tax_agent.datasource import UserProfile
from tax_agent.transactions import Transaction, TransactionDataSource
from tax_agent.validate import CheckedDataSource, Flag, check_rows, describe, topic_flags

YEAR = 2025


def tx(date, amount=30_000, merchant="가게", method="credit", category="general"):
    return Transaction(date, amount, merchant, method, category)


def monthly_rent(skip=()):
    return [tx(f"2025-{m:02d}-05", 500_000, "월세 이체", "other", "rent") for m in range(1, 13) if m not in skip]


def test_a_payment_that_appears_twice_is_flagged_once_on_the_copy():
    flags = check_rows([tx("2025-03-01"), tx("2025-03-01"), tx("2025-03-02")], YEAR)
    assert [f.check for f in flags] == ["duplicate"]


def test_two_different_payments_on_the_same_day_are_not_duplicates():
    assert check_rows([tx("2025-03-01", 30_000), tx("2025-03-01", 31_000), tx("2025-03-01", 30_000, "다른 가게")], YEAR) == []


def test_a_row_outside_the_tax_year_is_flagged_and_the_other_checks_ignore_it():
    rows = [tx("2024-12-30", 1)] + [tx(f"2025-{m:02d}-10", 30_000 + m * 1_000) for m in range(1, 7)]
    assert [f.check for f in check_rows(rows, YEAR)] == ["out_of_year"]


def test_an_amount_far_from_the_median_of_its_category_is_flagged():
    usual = [tx(f"2025-{m:02d}-10", 30_000 + m * 1_000) for m in range(1, 6)]
    flags = check_rows(usual + [tx("2025-07-10", 30)], YEAR)
    assert [(f.check, f.key[1]) for f in flags] == [("amount_outlier", 30)]
    assert check_rows(usual + [tx("2025-07-10", 3_000)], YEAR) == []  # ten times smaller is ordinary spread


def test_without_enough_rows_in_the_category_there_is_no_median_to_judge_by():
    assert check_rows([tx(f"2025-{m:02d}-10", 30_000) for m in range(1, 4)] + [tx("2025-07-10", 30)], YEAR) == []


def test_the_median_is_taken_per_category():
    rows = monthly_rent() + [tx(f"2025-{m:02d}-{10 + m}", 30_000 + m) for m in range(1, 6)]
    assert check_rows(rows, YEAR) == []


def test_a_missing_month_in_a_monthly_payment_is_flagged():
    assert check_rows(monthly_rent(skip=(5,)), YEAR) == [Flag("recurring_gap", ("rent", 500_000, "other", 5))]


def test_a_missing_first_or_last_month_cannot_be_seen():
    assert check_rows(monthly_rent(skip=(1,)), YEAR) == []
    assert check_rows(monthly_rent(skip=(12,)), YEAR) == []


def test_it_is_only_a_series_when_it_repeats_once_a_month_on_a_regular_day():
    assert check_rows([r for r in monthly_rent(skip=(3,)) if int(r.date[5:7]) <= 5], YEAR) == []  # 4 months only
    twice = monthly_rent(skip=(3,)) + [tx("2025-06-05", 500_000, "월세 이체", "other", "rent")]
    assert check_rows(twice, YEAR)[0].check == "duplicate" and all(f.check != "recurring_gap" for f in check_rows(twice, YEAR))
    irregular = [tx(f"2025-{m:02d}-{5 if m % 2 else 25:02d}", 500_000, "월세", "other", "rent") for m in range(1, 13) if m != 5]
    assert check_rows(irregular, YEAR) == []


def test_clean_rows_get_no_flags_and_the_rows_are_not_changed():
    rows = monthly_rent() + [tx("2025-02-03", 12_000), tx("2025-02-04", 80_000, category="medical")]
    before = list(rows)
    assert check_rows(rows, YEAR) == [] and rows == before


# --- the part that tells an agent: describe, topic_flags and CheckedDataSource

def test_a_flag_knows_the_category_of_the_row_or_series_it_is_about():
    assert check_rows([tx("2025-03-01", category="medical")] * 2, YEAR)[0].category == "medical"
    assert check_rows(monthly_rent(skip=(5,)), YEAR)[0].category == "rent"


def test_a_description_says_what_looks_wrong_and_which_row():
    dup = check_rows([tx("2025-03-01", 30_000, "가게", "credit")] * 2, YEAR)[0]
    assert describe(dup, YEAR) == "possible duplicate: 가게 30,000 KRW on 2025-03-01 (credit) appears more than once in the export, so it may be counted twice"
    gap = check_rows(monthly_rent(skip=(5,)), YEAR)[0]
    assert "500,000 KRW" in describe(gap, YEAR) and "month 5" in describe(gap, YEAR)
    old = check_rows([tx("2024-12-30", 9_000)], YEAR)[0]
    assert "outside 2025" in describe(old, YEAR) and "9,000 KRW" in describe(old, YEAR)
    usual = [tx(f"2025-{m:02d}-10", 30_000 + m * 1_000) for m in range(1, 6)]
    odd = check_rows(usual + [tx("2025-07-10", 30)], YEAR)[0]
    assert "unusual amount" in describe(odd, YEAR) and "unit mistake" in describe(odd, YEAR)


def test_a_topic_only_hears_about_the_rows_that_feed_it():
    rows = [tx("2025-03-01", category="general")] * 2 + [tx("2025-04-01", 80_000, category="medical")] * 2
    assert [f.category for f in topic_flags(rows, YEAR, "card")] == ["general"]
    assert [f.category for f in topic_flags(rows, YEAR, "medical")] == ["medical"]
    assert topic_flags(rows, YEAR, "rent") == []


def test_the_checked_source_has_the_numbers_of_the_plain_source_and_adds_what_the_checks_noticed():
    profile = UserProfile("u1", 60_000_000, False)
    rows = [tx("2025-03-01")] * 2 + [tx("2025-04-01", 80_000, category="medical")]
    plain, checked = TransactionDataSource(profile, rows), CheckedDataSource(profile, rows)
    assert checked.get_card_spending("u1", YEAR) == plain.get_card_spending("u1", YEAR)
    assert checked.get_medical_expenses("u1", YEAR) == plain.get_medical_expenses("u1", YEAR)
    assert len(checked.data_warnings("u1", "card", YEAR)) == 1 and "duplicate" in checked.data_warnings("u1", "card", YEAR)[0]
    assert checked.data_warnings("u1", "medical", YEAR) == []  # the duplicate is not in the medical rows
    with pytest.raises(KeyError):
        checked.data_warnings("someone else", "card", YEAR)
