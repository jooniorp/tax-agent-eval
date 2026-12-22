"""Where does a data fault go, and does anything notice it? Put one slip into a synthetic user's export and
follow it through the layers that need no model.

    uv run fault-eval                    # 50 users x 5 faults x 3 topics
    uv run fault-eval --users 200 --faults missing,duplicate

For every user, fault and topic (card, rent, medical) one row that feeds the topic gets the slip (see
faults.py), and the user's deduction is computed again from the faulty rows. Three layers are followed:
  1. the export, with the fault;
  2. the aggregation (card_spending, rent_payments, medical_expenses): did the calculator's input change?
  3. the calculator: did the deduction change, and by how much?
So every case ends in one of three places: absorbed by the aggregation (the input did not change, e.g. the
year filter drops a row from the year before), absorbed by the calculator's rules (the input changed but the
deduction did not: under the 25% threshold, over a cap), or passed on to the deduction.

The row checks of validate.py then look at the faulty export. A fault counts as *noticed* when the check meant
for it (EXPECTED below) raises a flag that the clean export did not have. A flag the clean export already had
is not credit for the check, and a flag from some other check is counted separately as unexpected. The same
checks run on the clean exports too: whatever they flag there is a false alarm.

Not measured here: the agent's answer. No model is called and nothing costs money. The numbers describe
single-row slips that we chose, on synthetic users, not how often a real export has them.
"""
import argparse
import random
import statistics
import sys
from collections import Counter
from dataclasses import dataclass

from tax_agent.evaluation.classify_eval import TOPICS, YEAR, deductions, names_in
from tax_agent.faults import FAULTS, inject
from tax_agent.simulation import SimUser, simulate_user
from tax_agent.transactions import Transaction, card_spending, medical_expenses, rent_payments
from tax_agent.validate import check_rows

LAYERS = ("aggregation", "rules", "deduction")

# Which row check is meant to notice which fault. A cancellation that was never exported leaves nothing to see.
EXPECTED: dict[str, tuple[str, ...]] = {
    "missing": ("recurring_gap",),  # only if the row was one month of a monthly payment
    "duplicate": ("duplicate",),
    "unit": ("amount_outlier",),
    "refund_unapplied": (),
    "out_of_year": ("out_of_year",),
}


def topic_input(user: SimUser, rows: list[Transaction], topic: str, year: int = YEAR):
    """What the calculator of this topic takes as input, computed from these rows."""
    if topic == "card":
        return card_spending(rows, year, user.profile.gross_salary)
    if topic == "rent":
        return rent_payments(rows, year)
    return medical_expenses(rows, year)


@dataclass(frozen=True)
class Outcome:
    seed: int
    fault: str
    topic: str
    truth: int  # deduction from the clean rows
    faulty: int  # deduction from the rows with the fault
    input_changed: bool  # did the aggregation hand the calculator something different?
    flagged: tuple[str, ...] = ()  # the checks that raised a flag the clean export did not have, one entry per flag

    @property
    def error(self) -> int:
        return self.faulty - self.truth

    @property
    def layer(self) -> str:
        """Where the fault stopped: "aggregation", "rules", or "deduction" (it reached the answer's number)."""
        if not self.input_changed:
            return "aggregation"
        return "rules" if self.error == 0 else "deduction"

    @property
    def noticed(self) -> bool:
        return any(check in EXPECTED[self.fault] for check in self.flagged)

    @property
    def unexpected(self) -> bool:
        return any(check not in EXPECTED[self.fault] for check in self.flagged)


def faulty_export(user: SimUser, fault: str, topic: str) -> list[Transaction] | None:
    """The user's rows with this fault in a row that feeds `topic`, or None when there is no such row. The same slip every time."""
    return inject(fault, user.transactions, topic, YEAR, random.Random(f"{user.seed}:{fault}:{topic}"))


def evaluate(users: int = 50, faults: tuple[str, ...] = FAULTS, topics: tuple[str, ...] = TOPICS) -> list[Outcome]:
    outcomes = []
    for seed in range(users):
        user = simulate_user(seed, YEAR)
        clean = deductions(user, user.transactions)
        clean_flags = set(check_rows(user.transactions, YEAR))
        for fault in faults:
            for topic in topics:
                rows = faulty_export(user, fault, topic)
                if rows is None:
                    continue
                new_flags = set(check_rows(rows, YEAR)) - clean_flags
                outcomes.append(Outcome(
                    seed, fault, topic, clean[topic], deductions(user, rows)[topic],
                    topic_input(user, rows, topic) != topic_input(user, user.transactions, topic),
                    tuple(sorted(f.check for f in new_flags)),
                ))
    return outcomes


def false_alarms(users: int = 50) -> tuple[int, Counter]:
    """(users whose clean export gets at least one flag, flags by check over all the clean exports)."""
    flagged_users, by_check = 0, Counter()
    for seed in range(users):
        flags = set(check_rows(simulate_user(seed, YEAR).transactions, YEAR))
        flagged_users += bool(flags)
        by_check.update(f.check for f in flags)
    return flagged_users, by_check


def _share(count: int, n: int) -> str:
    return f"{count / n:>8.0%}" if n else f"{'-':>8}"


def _row(label: str, topic: str, part: list[Outcome]) -> str:
    n = len(part)
    if not n:
        return f"{label:<18}{topic:<9}{0:>5}  (적용할 행이 없음)"
    share = {layer: sum(o.layer == layer for o in part) / n for layer in LAYERS}
    reached = [o for o in part if o.layer == "deduction"]
    errors = [abs(o.error) for o in reached]
    median = f"{statistics.median(errors):>11,.0f}" if errors else f"{'-':>11}"
    largest = f"{max(errors):>11,}" if errors else f"{'-':>11}"
    return (f"{label:<18}{topic:<9}{n:>5}{share['aggregation']:>9.0%}{share['rules']:>9.0%}{share['deduction']:>9.0%}"
            f"{median}{largest}{_share(sum(o.noticed for o in part), n)}{_share(sum(o.noticed for o in reached), len(reached))}")


def format_report(
    outcomes: list[Outcome], users: int, faults: tuple[str, ...], topics: tuple[str, ...],
    alarms: tuple[int, Counter] | None = None,
) -> str:
    lines = [
        f"[fault-eval] 사용자 {users}명 · 결함 {len(faults)}종 · 주제 {len(topics)}개 · 모델 호출 없음(비용 0) · 범주는 참값 그대로(분류기 제외)",
        "결함 한 건이 어디서 멈추고 누가 알아챘는가 (적용된 경우만). 흡수 = 공제액이 안 바뀜. 오차 = 공제액이 바뀐 경우의 |차이| (원)",
        "감지 = 그 결함용 행 검사가 깨끗한 내보내기에 없던 경고를 냄. '전파 중 감지'는 공제액이 바뀐 사례만의 감지율",
        f"{'결함':<18}{'주제':<9}{'적용':>5}{'집계흡수':>9}{'규칙흡수':>9}{'전파':>9}{'오차 중앙값':>11}{'최대 오차':>11}{'감지':>8}{'전파 중 감지':>8}",
    ]
    for fault in faults:
        mine = [o for o in outcomes if o.fault == fault]
        lines.append(_row(fault, "전체", mine))
        for topic in topics:
            lines.append(_row("", topic, [o for o in mine if o.topic == topic]))
    reached = [o for o in outcomes if o.layer == "deduction"]
    silent = [o for o in reached if not o.noticed]
    lines.append(f"공제액이 바뀌었는데 예상한 검사의 경고가 없던 사례(조용한 오류): {len(silent)}/{len(reached)}")
    unexpected = Counter(o.fault for o in outcomes if o.unexpected)
    if unexpected:
        lines.append("예상 밖 검사의 새 경고가 붙은 사례: " + " · ".join(f"{fault} {n}" for fault, n in unexpected.items()))
    if alarms is not None:
        flagged_users, by_check = alarms
        detail = " · ".join(f"{check} {n}" for check, n in by_check.items()) or "없음"
        lines.append(f"깨끗한 내보내기의 경고(오탐): 사용자 {users}명 중 {flagged_users}명, 경고 {sum(by_check.values())}건 ({detail})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fault-eval", description="Follow one data fault through aggregation and rules, and see if a row check notices it.")
    parser.add_argument("--users", type=int, default=50)
    parser.add_argument("--faults", type=names_in(FAULTS), default=",".join(FAULTS), help=f"comma-separated: {','.join(FAULTS)}")
    parser.add_argument("--topics", type=names_in(TOPICS), default=",".join(TOPICS), help="comma-separated: card,rent,medical")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    faults, topics = args.faults, args.topics
    print(f"[fault-eval] {args.users} users x {len(faults)} faults x {len(topics)} topics | no model is called | cost: $0", flush=True)
    print(format_report(evaluate(args.users, faults, topics), args.users, faults, topics, false_alarms(args.users)))
