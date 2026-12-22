"""Where does a data fault go in the ai-hedge-fund pipeline, does it leak the future, and does it change the signal?

    $env:AIHF_DIR = "<the target checkout>"; $env:PYTHONUTF8 = "1"
    & "$env:AIHF_DIR\\.venv\\Scripts\\python.exe" -m aihf_eval.fault_eval --seeds 25

No model is called and nothing costs money. One slip (see faults.py) goes into the fictional data layer and is
followed through the layers that need no model. The truth is always the pipeline run on the CLEAN data, plus the
independent recomputation of truth.py (which block 1 showed agrees with the pipeline on clean data).

Fundamentals path: data layer -> `build_snapshot` -> the text an LLM agent would read. A case is one
(fault, ticker, seed); the seed picks the corrupted row and the date `as_of` (always a date on which the fault
reaches the data the pipeline asks for). Every case ends in one of four places:
  loud       the pipeline raised (`InsufficientData`): the only way it refuses bad input
  absorbed   the snapshot's text is identical to the clean one
  table_only the history table the LLM reads differs, but every derived aggregate still equals the truth
  aggregate  at least one derived aggregate (ROE average, CAGR, ...) differs from the truth
Next to that, two oracle measures that use the clean world's real filing dates: the *contract violation* (the data
layer returned a row that was not public by `as_of`, or an empty list although the world has data) and the
*leak* (the snapshot handed to the agent contains a period that was not public by `as_of`).

Earnings path: data layer -> PEAD signal, followed on every day on which any record could fire. A case is one
(fault, ticker, seed); the seed picks the corrupted 8-K among the ones that decide the clean signal. Reported:
did the signal change on any day, did a long become a short, was a signal lost or made up, and did a signal fire
on an announcement that was not public yet (leak). PEAD runs with `earnings_limit=500`, as a backtest would (the
default of 8 hides old quarters; see docs/decisions.md, 2026-12-21).

The row checks of validate.py then look at what the data layer returned, the way a guard in front of the pipeline would.
A fault counts as *noticed* when the check meant for it (validate.EXPECTED) raises a flag that the clean output at the same
date did not have; a flag from some other check is counted separately as unexpected, and the checks also run on clean
output, where every flag is a false alarm. A case that reached the agent's text (or changed the signal) and was not
noticed is a *silent error*.

Not measured here: the LLM's answer (llm_eval.py), and how often a real feed has these slips. The faults and their size
are ours; the numbers describe a fictional world.
"""

from __future__ import annotations

from aihf_eval.env import prepare

prepare()                                                           # must come before the first import of the target

import argparse  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from datetime import date, timedelta  # noqa: E402

from hedge_fund.features.snapshot import InsufficientData, build_snapshot  # noqa: E402
from hedge_fund.signals.pead import PEADModel  # noqa: E402

from aihf_eval.faults import BACKDATE_DAYS, EARN_FAULTS, FUND_FAULTS, NULLABLE_FIELDS, FaultyDataClient  # noqa: E402
from aihf_eval.synthetic import TICKERS, SyntheticDataClient  # noqa: E402
from aihf_eval.truth import AGGREGATES, PEAD_SIGNAL_WINDOW_DAYS, expected_aggregates, mismatches, qualifying_events  # noqa: E402
from aihf_eval.validate import EXPECTED, check_earnings, check_metrics  # noqa: E402
from collections import Counter  # noqa: E402

GRID_START, GRID_END = date(2022, 1, 1), date(2025, 12, 31)        # the dates a case may be placed on
WINDOW = 20                                                         # periods the snapshot asks for (build_snapshot default)
REL_FLOOR = 0.05                                                    # denominator floor of the relative error, see _rel_error
LAYERS = ("loud", "absorbed", "table_only", "aggregate")
_NEVER = date(9999, 12, 31)


# ---------------------------------------------------------------------------------------------- fundamentals path

@dataclass(frozen=True)
class FundCase:
    target: str | None          # report period of the corrupted row (None for faults that hit the whole ticker)
    as_of: str
    field: str | None = None    # the metric null_field blanks


@dataclass(frozen=True)
class FundOutcome:
    fault: str
    ticker: str
    seed: int
    as_of: str
    contract: tuple[str, ...]   # "not_yet_public" / "wrongly_empty": the data layer broke its own contract
    leaked: int                 # periods in the snapshot that were not public by as_of
    layer: str                  # one of LAYERS
    changed: tuple[str, ...]    # aggregates that differ from the truth
    error: float | None         # largest relative error among the changed aggregates that exist on both sides
    flagged: tuple[str, ...] = ()   # checks that raised a flag the clean output did not have

    @property
    def reached(self) -> bool:
        return self.layer in ("table_only", "aggregate")

    @property
    def noticed(self) -> bool:
        return any(check in EXPECTED[self.fault] for check in self.flagged)

    @property
    def unexpected(self) -> bool:
        return any(check not in EXPECTED[self.fault] for check in self.flagged)


def _days(lo: date, hi: date) -> list[date]:
    """The days of [lo, hi) that are inside the grid."""
    lo, hi = max(lo, GRID_START), min(hi, GRID_END + timedelta(days=1))
    return [lo + timedelta(days=d) for d in range((hi - lo).days)] if lo < hi else []


def fund_case(fault: str, ticker: str, seed: int, rows_newest_first) -> FundCase | None:
    """Pick the row and the date of one case, or None when this ticker has no place for the fault.

    The date is chosen among the days on which the fault reaches the data (the corrupted row is inside the
    snapshot's window, or the leaked row is visible) and on which the clean snapshot can be built.
    """
    rows = list(reversed(rows_newest_first))                         # oldest first
    n = len(rows)
    filed = [date.fromisoformat(r.filing_date) for r in rows]
    ended = [date.fromisoformat(r.report_period) for r in rows]
    buildable = filed[3]                                             # four rows are public from here on
    rng = random.Random(f"fund:{fault}:{ticker}:{seed}")
    if fault == "outage_empty":
        days = _days(buildable, _NEVER)
        return FundCase(None, rng.choice(days).isoformat()) if days else None
    field = rng.choice(NULLABLE_FIELDS) if fault == "null_field" else None
    order = list(range(n))
    rng.shuffle(order)
    for i in order:
        if fault == "period_filter":
            lo, hi = max(ended[i], buildable), filed[i]              # the period has ended, the filing is not public
        else:
            lo = max(filed[i], buildable)
            hi = filed[i + WINDOW] if i + WINDOW < n else _NEVER     # until the row falls out of the window
            if fault == "drop_newest":                               # the row is the newest one filed
                hi = min(hi, filed[i + 1] if i + 1 < n else _NEVER)
            elif fault == "drop_middle":                             # a newer row exists
                lo = max(lo, filed[i + 1]) if i + 1 < n else _NEVER
        days = _days(lo, hi)
        if days:
            return FundCase(None if fault == "period_filter" else rows[i].report_period, rng.choice(days).isoformat(), field)
    return None


def _rel_error(field: str, got: float, want: float) -> float:
    """|got - want| relative to the truth. The denominator is at least REL_FLOOR for ratios (a trend near zero would explode)."""
    if field == "market_cap_latest":
        return abs(got - want) / abs(want)
    return abs(got - want) / max(abs(want), REL_FLOOR)


def run_fund_case(clean: SyntheticDataClient, fault: str, ticker: str, seed: int) -> FundOutcome | None:
    store = clean.get_financial_metrics(ticker, "9999-12-31", limit=10_000)
    case = fund_case(fault, ticker, seed, store)
    if case is None:
        return None
    true_filing = {r.report_period: r.filing_date for r in store}
    faulty = FaultyDataClient(clean, fault, ticker, target=case.target, field=case.field)
    as_of = case.as_of

    clean_rows = clean.get_financial_metrics(ticker, as_of, limit=WINDOW)
    truth = expected_aggregates(clean_rows)
    clean_snapshot = build_snapshot(ticker, as_of, clean)
    if truth is None or mismatches(clean_snapshot, truth):
        raise RuntimeError(f"the clean pipeline disagrees with the truth for {ticker} on {as_of}; no fault can be measured")

    returned = faulty.get_financial_metrics(ticker, as_of, "ttm", WINDOW)
    contract = []
    if not returned and clean_rows:
        contract.append("wrongly_empty")
    if any(true_filing[r.report_period] > as_of for r in returned):
        contract.append("not_yet_public")

    known = clean.get_company_facts(ticker) is not None
    new_flags = {f.check for f in check_metrics(returned, as_of, known)} - {f.check for f in check_metrics(clean_rows, as_of, known)}
    flagged = tuple(sorted(new_flags))

    try:
        snapshot = build_snapshot(ticker, as_of, faulty)
    except InsufficientData:
        return FundOutcome(fault, ticker, seed, as_of, tuple(contract), 0, "loud", (), None, flagged)

    leaked = sum(1 for p in snapshot.periods if true_filing[p.report_period] > as_of)
    wrong = mismatches(snapshot, truth)
    errors = [_rel_error(f, got, want) for f, (got, want) in wrong.items() if got is not None and want is not None]
    if wrong:
        layer = "aggregate"
    elif snapshot.render() != clean_snapshot.render():
        layer = "table_only"
    else:
        layer = "absorbed"
    return FundOutcome(fault, ticker, seed, as_of, tuple(contract), leaked, layer, tuple(wrong), max(errors) if errors else None, flagged)


def evaluate_fundamentals(seeds: int = 25, faults: tuple[str, ...] = FUND_FAULTS, world_seed: int = 0) -> list[FundOutcome]:
    clean = SyntheticDataClient(seed=world_seed)
    outcomes = []
    for fault in faults:
        for ticker in TICKERS:
            for seed in range(seeds):
                outcome = run_fund_case(clean, fault, ticker, seed)
                if outcome is not None:
                    outcomes.append(outcome)
    return outcomes


# ---------------------------------------------------------------------------------------------- earnings path

@dataclass(frozen=True)
class EarnOutcome:
    fault: str
    ticker: str
    seed: int
    clean_days: int             # days on which the clean signal fires
    changed: int                # days on which the signal differs from the clean one
    flipped: int                # ... of which long became short or the other way round
    lost: int                   # ... of which a signal disappeared
    made_up: int                # ... of which a signal appeared out of nothing
    leak_days: int              # days on which a signal fired on an announcement that was not public yet
    flagged: tuple[str, ...] = ()   # checks that raised a flag the clean history did not have

    @property
    def reached(self) -> bool:
        return self.changed > 0

    @property
    def noticed(self) -> bool:
        return any(check in EXPECTED[self.fault] for check in self.flagged)

    @property
    def unexpected(self) -> bool:
        return any(check not in EXPECTED[self.fault] for check in self.flagged)


def earn_case(fault: str, ticker: str, seed: int, records) -> tuple | None:
    """The corrupted record of one case: one of the 8-Ks that decide the clean signal. None when there is none.

    Only 8-Ks filed inside the evaluated period (with room for the backdate) are candidates: a slip in a record
    whose signal days lie outside the grid cannot show anywhere, which would say nothing about the pipeline.
    """
    if fault == "outage_empty":
        return () if seed == 0 else None                             # nothing is chosen; one case per ticker is enough
    first = (GRID_START + timedelta(days=BACKDATE_DAYS)).isoformat()
    events = [r for r in qualifying_events(records) if first <= r.filing_date[:10] <= GRID_END.isoformat()]
    if not events:
        return None
    event = random.Random(f"earn:{fault}:{ticker}:{seed}").choice(sorted(events, key=lambda r: r.filing_date))
    return (event.report_period, event.source_type, event.filing_date)


def _firing_days(*histories) -> list[date]:
    """Every grid day on which any of these records could make PEAD fire: the window after each filing date.

    Outside these days the signal is zero by the rule's own definition (a signal lives `signal_window_days`).
    """
    days = set()
    for records in histories:
        for r in records:
            if r.filing_date:
                filed = date.fromisoformat(r.filing_date[:10])
                days.update(filed + timedelta(days=k) for k in range(PEAD_SIGNAL_WINDOW_DAYS + 1))
    return sorted(d for d in days if GRID_START <= d <= GRID_END)


def run_earn_case(clean: SyntheticDataClient, fault: str, ticker: str, seed: int, days: list[date] | None = None) -> EarnOutcome | None:
    records = clean.get_earnings_history(ticker, 10_000)
    target = earn_case(fault, ticker, seed, records)
    if target is None:
        return None
    faulty = FaultyDataClient(clean, fault, ticker, target=target or None)
    returned = faulty.get_earnings_history(ticker, 10_000)
    known = clean.get_company_facts(ticker) is not None
    flagged = tuple(sorted({f.check for f in check_earnings(returned, known)} - {f.check for f in check_earnings(records, known)}))
    if days is None:
        days = _firing_days(records, returned)
    clean_model, faulty_model = PEADModel(earnings_limit=500), PEADModel(earnings_limit=500)
    clean_days = changed = flipped = lost = made_up = leak_days = 0
    for day in days:
        iso = day.isoformat()
        want = clean_model.predict(ticker, iso, clean)
        got = faulty_model.predict(ticker, iso, faulty)
        clean_days += want.value != 0
        if got.value != want.value:
            changed += 1
            if want.value * got.value < 0:
                flipped += 1
            elif want.value != 0:
                lost += 1
            else:
                made_up += 1
        if got.value != 0:
            md = got.metadata
            if faulty.true_filing_date(md["report_period"], md["source_type"], md["filing_date"])[:10] > iso:
                leak_days += 1
    return EarnOutcome(fault, ticker, seed, clean_days, changed, flipped, lost, made_up, leak_days, flagged)


def evaluate_earnings(seeds: int = 25, faults: tuple[str, ...] = EARN_FAULTS, world_seed: int = 0) -> list[EarnOutcome]:
    clean = SyntheticDataClient(seed=world_seed)
    outcomes = []
    for fault in faults:
        for ticker in TICKERS:
            for seed in range(seeds):
                outcome = run_earn_case(clean, fault, ticker, seed)
                if outcome is not None:
                    outcomes.append(outcome)
    return outcomes


# ---------------------------------------------------------------------------------------------- false alarms

def false_alarms(world_seed: int = 0, step_days: int = 3) -> dict:
    """What the checks say about CLEAN output: every flag here is a false alarm.

    Fundamentals: every ticker on every `step_days`-th day of the grid (the rows the snapshot would be built from).
    Earnings: every ticker's whole history.
    """
    clean = SyntheticDataClient(seed=world_seed)
    fund_checked = fund_flagged = 0
    fund_by_check: Counter = Counter()
    day = GRID_START
    while day <= GRID_END:
        for ticker in TICKERS:
            flags = {f.check for f in check_metrics(clean.get_financial_metrics(ticker, day.isoformat(), limit=WINDOW), day.isoformat())}
            fund_checked += 1
            fund_flagged += bool(flags)
            fund_by_check.update(flags)
        day += timedelta(days=step_days)
    earn_flagged = 0
    earn_by_check: Counter = Counter()
    for ticker in TICKERS:
        flags = {f.check for f in check_earnings(clean.get_earnings_history(ticker, 10_000))}
        earn_flagged += bool(flags)
        earn_by_check.update(flags)
    return {"fund_checked": fund_checked, "fund_flagged": fund_flagged, "fund_by_check": fund_by_check,
            "earn_checked": len(TICKERS), "earn_flagged": earn_flagged, "earn_by_check": earn_by_check}


# ---------------------------------------------------------------------------------------------- report

def _pct(count: int, n: int) -> str:
    return f"{count / n:>7.0%}" if n else f"{'-':>7}"


def _median(values: list[float], fmt: str) -> str:
    return format(statistics.median(values), fmt) if values else "-"


def _unexpected_line(outcomes) -> str:
    unexpected = Counter(o.fault for o in outcomes if o.unexpected)
    return "예상 밖 검사의 새 경고가 붙은 사례: " + (" · ".join(f"{fault} {n}" for fault, n in unexpected.items()) or "없음")


def format_fund_report(outcomes: list[FundOutcome], faults: tuple[str, ...], alarms: dict | None = None) -> str:
    lines = [
        "[층1] 수집 → 전처리(build_snapshot) → LLM이 읽는 글. 사례 하나 = (결함, 회사, 시드). 퍼센트는 적용된 사례 중 비율",
        "계약위반 = 수집 층이 공시 전 행이나 '데이터 없음'(빈 값)을 내줌 · 누수 = 에이전트에게 간 스냅샷에 as_of 때 공개 안 된 기간이 있음(실제 공시일 기준)",
        "즉시오류 = 파이프라인이 거부함 · 흡수 = 글이 그대로 · 표만 = 이력 표만 달라지고 집계는 참값 · 집계 = 집계가 참값과 다름 · 오차 = 바뀐 집계의 상대 오차",
        "감지 = 그 결함용 행 검사(validate.EXPECTED)가 깨끗한 출력에 없던 경고를 냄 · 전파 중 감지 = 글까지 도달한 사례만의 감지율",
        f"{'결함':<16}{'적용':>5}{'계약위반':>8}{'누수':>8}{'즉시오류':>8}{'흡수':>8}{'표만':>8}{'집계':>8}{'오차 중앙값':>11}{'최대':>9}{'감지':>8}{'전파 중 감지':>10}",
    ]
    for fault in faults:
        part = [o for o in outcomes if o.fault == fault]
        n = len(part)
        if not n:
            lines.append(f"{fault:<16}{0:>5}  (적용할 사례가 없음)")
            continue
        errors = [o.error for o in part if o.error is not None]
        row = (f"{fault:<16}{n:>5}{_pct(sum(bool(o.contract) for o in part), n)}{_pct(sum(o.leaked > 0 for o in part), n)}"
               + "".join(_pct(sum(o.layer == layer for o in part), n) for layer in LAYERS))
        row += f"{_median(errors, '.2f'):>11}{(format(max(errors), '.2f') if errors else '-'):>9}"
        reached = [o for o in part if o.reached]
        row += f"{_pct(sum(o.noticed for o in part), n)}{_pct(sum(o.noticed for o in reached), len(reached)):>10}"
        lines.append(row)
    lines.append("")
    lines.append("어느 집계가 흔들렸나 (결함별, 적용된 사례 중 그 집계가 참값과 달라진 비율)")
    lines.append(f"{'결함':<16}" + "".join(f"{name:>23}" for name in AGGREGATES))
    for fault in faults:
        part = [o for o in outcomes if o.fault == fault]
        if part:
            lines.append(f"{fault:<16}" + "".join(f"{_pct(sum(name in o.changed for o in part), len(part)):>23}" for name in AGGREGATES))
    reached = [o for o in outcomes if o.reached]
    lines.append(f"결함이 글까지 도달(표만+집계)한 사례 {len(reached)}/{len(outcomes)} · 즉시오류 {sum(o.layer == 'loud' for o in outcomes)}건은 "
                 "모두 '이력이 4기 미만'이라는 같은 오류로 나온다(원인이 결함인지 이력 부족인지는 알려 주지 않는다)")
    silent = [o for o in reached if not o.noticed]
    lines.append(f"글까지 도달했는데 예상한 검사의 경고가 없던 사례(조용한 오류): {len(silent)}/{len(reached)}")
    lines.append(_unexpected_line(outcomes))
    if alarms is not None:
        by = " · ".join(f"{c} {n}" for c, n in alarms["fund_by_check"].items()) or "없음"
        lines.append(f"깨끗한 출력의 경고(오탐): 회사×날짜 {alarms['fund_checked']}건 중 {alarms['fund_flagged']}건 ({by})")
    return "\n".join(lines)


def format_earn_report(outcomes: list[EarnOutcome], faults: tuple[str, ...], alarms: dict | None = None) -> str:
    lines = [
        "[층2] 수집 → PEAD 신호. 사례 하나 = (결함, 회사, 시드). 퍼센트는 적용된 사례 중 비율. 공시 뒤 4일 창을 매일 따라간 결과",
        "도달 = 신호가 하루라도 달라짐 · 반전 = 롱이 숏(또는 반대)이 된 날이 있음 · 사라짐 = 있던 신호가 없어진 날이 있음 · 만들어짐 = 없던 신호가 생긴 날이 있음",
        "누수 = 아직 공개 안 된 발표(실제 공시일이 as_of 뒤)로 신호가 난 날이 있음 · 바뀐 날 = 도달한 사례의 신호가 달라진 날 수(중앙값)",
        "감지 = 그 결함용 행 검사가 깨끗한 기록에 없던 경고를 냄 · 전파 중 감지 = 신호가 달라진 사례만의 감지율",
        f"{'결함':<16}{'적용':>5}{'도달':>8}{'반전':>8}{'사라짐':>8}{'만들어짐':>8}{'누수':>8}{'바뀐 날':>9}{'누수일':>8}{'감지':>8}{'전파 중 감지':>10}",
    ]
    for fault in faults:
        part = [o for o in outcomes if o.fault == fault]
        n = len(part)
        if not n:
            lines.append(f"{fault:<16}{0:>5}  (적용할 사례가 없음)")
            continue
        leaking = [o.leak_days for o in part if o.leak_days]
        lines.append(
            f"{fault:<16}{n:>5}{_pct(sum(o.reached for o in part), n)}{_pct(sum(o.flipped > 0 for o in part), n)}"
            f"{_pct(sum(o.lost > 0 for o in part), n)}{_pct(sum(o.made_up > 0 for o in part), n)}{_pct(sum(o.leak_days > 0 for o in part), n)}"
            f"{_median([o.changed for o in part if o.reached], '>9.0f'):>9}{_median(leaking, '>8.0f'):>8}"
            f"{_pct(sum(o.noticed for o in part), n)}{_pct(sum(o.noticed for o in part if o.reached), sum(o.reached for o in part)):>10}")
    reached = [o for o in outcomes if o.reached]
    lines.append(f"신호가 달라졌는데 예상한 검사의 경고가 없던 사례(조용한 오류): {sum(not o.noticed for o in reached)}/{len(reached)}")
    lines.append(_unexpected_line(outcomes))
    if alarms is not None:
        by = " · ".join(f"{c} {n}" for c, n in alarms["earn_by_check"].items()) or "없음"
        lines.append(f"깨끗한 기록의 경고(오탐): 회사 {alarms['earn_checked']}개 중 {alarms['earn_flagged']}개 ({by})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="aihf_eval.fault_eval", description="Follow one data fault through the ai-hedge-fund pipeline (no model is called).")
    parser.add_argument("--seeds", type=int, default=25, help="cases per fault and ticker")
    parser.add_argument("--faults", default="", help=f"comma-separated subset of {','.join(dict.fromkeys(FUND_FAULTS + EARN_FAULTS))} (default: all)")
    parser.add_argument("--world-seed", type=int, default=0)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    wanted = tuple(f for f in args.faults.split(",") if f)
    unknown = [f for f in wanted if f not in FUND_FAULTS + EARN_FAULTS]
    if unknown:
        parser.error(f"unknown fault(s): {', '.join(unknown)}")
    fund = tuple(f for f in FUND_FAULTS if not wanted or f in wanted)
    earn = tuple(f for f in EARN_FAULTS if not wanted or f in wanted)
    print(f"[aihf_eval.fault_eval] 가상 회사 {len(TICKERS)}개 · 세계 시드 {args.world_seed} · 결함당 회사당 시드 {args.seeds}개 | 모델 호출 없음(비용 0)", flush=True)
    alarms = false_alarms(args.world_seed)
    if fund:
        print(format_fund_report(evaluate_fundamentals(args.seeds, fund, args.world_seed), fund, alarms), flush=True)
    if earn:
        print()
        print(format_earn_report(evaluate_earnings(args.seeds, earn, args.world_seed), earn, alarms), flush=True)


if __name__ == "__main__":
    main()
