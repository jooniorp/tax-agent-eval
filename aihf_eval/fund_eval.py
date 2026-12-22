"""Does a data fault reach the fund's trades, and does a row check in front of the agents stop it?  (milestone 14)

    $env:AIHF_DIR = "<the target checkout>"; $env:PYTHONUTF8 = "1"
    & "$env:AIHF_DIR\\.venv\\Scripts\\python.exe" -m aihf_eval.fund_eval --dry-run     # the number of calls and the cost, calls nothing
    & "$env:AIHF_DIR\\.venv\\Scripts\\python.exe" -m aihf_eval.fund_eval --fake        # the whole run with made-up answers, free
    & "$env:AIHF_DIR\\.venv\\Scripts\\python.exe" -m aihf_eval.fund_eval               # makes the calls

The target is used the way its users use it: its example mandate (`fund/example.yaml`: Graham, Buffett and Munger as LLM
agents plus the rule-based earnings drift, weekly, risk limits, trading costs) goes through its own `backtest_fund`
with the prompts a backtest uses (company names and dates withheld). Three things are replaced: the data (fictional
companies and prices, the benchmark included), the model (`claude-haiku-5-5`), and the table of company sizes the
target would download (a made-up one).

A case is (world, company, fault): one slip in one company's data, there from the day it enters the store. Seven runs
are compared with the clean backtest of the same world:
  faulty           the fault, nothing in front of it
  control          clean data, but wherever the fault changes the text an agent reads, the clean text is asked again.
                   Everything else reuses the clean run's answers, so this is the model's own noise in the same places
  faulty+block     the fault, with the row checks hiding a flagged company (guard.py)
  faulty+repair    the fault, with the row checks taking out only what they flag
  clean+block, clean+repair     the checks on clean data: what false alarms cost
Distance from the clean run is measured at every layer, from the first rebalance whose text the fault changed:
opinion, blended conviction, target weight of the company, the whole book (the main measure: the share of the capital
that is placed differently, cash included), the orders, and the net asset value.

The unit of the significance test is the world, not the case: cases of one world share the prices and the clean answers.

Model calls happen once, before any backtest: every text the runs will need is collected, asked in parallel under a cost
cap, and stored in `aihf_eval/results/` (git-ignored). The backtests only read stored answers, so they cost nothing and
a second run asks nothing again.

Limits: fictional companies and prices (the prices ignore the fundamentals, so a gain or a loss has no meaning, only the
size of the difference), three faults of our choosing, one model, one mandate. This says nothing about real returns.
"""

from __future__ import annotations

from aihf_eval.env import prepare

prepare()                                                           # must come before the first import of the target

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

from hedge_fund.backtesting import backtest_fund  # noqa: E402
from hedge_fund.backtesting.fund import rebalance_grid  # noqa: E402
from hedge_fund.features.breakpoints import MEBreakpoints  # noqa: E402
from hedge_fund.features.snapshot import InsufficientData  # noqa: E402
from hedge_fund.fund import Fund, load_spec  # noqa: E402
from hedge_fund.llm import prompt_key  # noqa: E402
from hedge_fund.paths import EXAMPLE_MANDATE  # noqa: E402
from hedge_fund.signals import ALPHA_MODEL_REGISTRY, LLMAgent  # noqa: E402
from hedge_fund.signals.base import AlphaModel  # noqa: E402

from aihf_eval.faults import FaultyDataClient  # noqa: E402
from aihf_eval.guard import ACTIONS, GuardedDataClient  # noqa: E402
from aihf_eval.llm_eval import (CHARS_PER_TOKEN, ENV_FILE, EST_OUTPUT_TOKENS, MODEL, BudgetExceeded, ClaudeClient,  # noqa: E402
                                cost_usd, load_api_key, sign_test_p)
from aihf_eval.market import INDEX, MarketClient, sessions  # noqa: E402
from aihf_eval.synthetic import TICKERS, SyntheticDataClient  # noqa: E402

START, END = "2024-07-01", "2025-12-31"                             # 18 months, the length of the target's default backtest
STRIKE_FROM, STRIKE_TO = "2024-08-01", "2025-03-31"                 # the faulty row is filed in here: early enough to act for a while
FAULTS = ("drop_newest", "period_filter", "unit_percent")
CASE_ARMS = ("faulty", "control", *(f"faulty+{a}" for a in ACTIONS))
CLEAN_ARMS = tuple(f"clean+{a}" for a in ACTIONS)
RESULTS = Path(__file__).resolve().parent / "results"
DEFAULT_WORLDS, DEFAULT_COMPANIES, DEFAULT_MAX_COST_USD = 12, 2, 3.0
FIRST, AGAIN = "first", "again"                                     # which sample of the model's answer to a text

# Company sizes, one row per month: 20 made-up thresholds in $ millions. The real table is a download and is not used.
SIZES = MEBreakpoints({f"{y}{m:02d}": tuple(50.0 * 1.55 ** i for i in range(20)) for y in range(2019, 2027) for m in range(1, 13)})


# ---------------------------------------------------------------------------------------------- answers

class AnswerStore:
    """The model's answers by (sample, prompt), kept in a file so no text is ever paid for twice."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._answers: dict[str, dict] = {}
        if path is not None and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self._answers[row["key"]] = row["parsed"]

    def __len__(self) -> int:
        return len(self._answers)

    def view(self, sample: str) -> "_View":
        return _View(self, sample)

    def has(self, sample: str, key: str) -> bool:
        return f"{sample}:{key}" in self._answers

    def read(self, key: str) -> dict | None:
        parsed = self._answers.get(key)
        return None if parsed is None else {"parsed": parsed}

    def write(self, key: str, parsed: dict) -> None:
        with self._lock:
            self._answers[key] = parsed
            if self.path is not None:
                self.path.parent.mkdir(exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "parsed": parsed}, ensure_ascii=False) + "\n")


class _View:
    """One sample of the store, behind the interface of the target's `PromptCache`. Failed answers are not kept."""

    def __init__(self, store: AnswerStore, sample: str) -> None:
        self._store, self._sample = store, sample

    def get(self, key: str) -> dict | None:
        return self._store.read(f"{self._sample}:{key}")

    def put(self, key: str, record: dict) -> None:
        if "parsed" in record:
            self._store.write(f"{self._sample}:{key}", record["parsed"])


class StoredOnly:
    """The model during a backtest: every answer must already be in the store. A missing one becomes an abstention."""

    model = MODEL

    def complete(self, system: str, user: str) -> str:
        raise RuntimeError("no stored answer")


class FakeModel:
    """Made-up answers for free runs and tests: they follow the ratios of the text, with noise that differs per call."""

    model = MODEL
    stopped = False
    calls = input_tokens = output_tokens = 0
    cost_usd = max_cost_usd = 0.0

    def __init__(self, seed: int = 0) -> None:
        self._rng, self._lock = random.Random(seed), threading.Lock()

    def complete(self, system: str, user: str) -> str:
        newest = next(line for line in user.splitlines() if line.startswith("t-0 |")).split("|")
        pe, roe = (float(c) if c.strip() != "-" else 0.0 for c in newest[1:3])
        with self._lock:
            self.calls += 1
            score = (20 - pe) / 12 + min(roe, 1.0) + self._rng.gauss(0, 0.2)
        signal = "bullish" if score > 0.2 else "bearish" if score < -0.5 else "neutral"
        return json.dumps({"signal": signal, "confidence": round(min(95, 40 + 40 * abs(score))), "reasoning": "made up"})


# ---------------------------------------------------------------------------------------------- worlds, cases, arms

@dataclass(frozen=True)
class Case:
    world: int
    ticker: str
    fault: str
    target: str                                                     # report period of the row the fault hits


@lru_cache(maxsize=4)
def market(world: int) -> MarketClient:
    return MarketClient(SyntheticDataClient(seed=world), seed=world)


def plan_cases(worlds: int, companies: int = DEFAULT_COMPANIES, faults: tuple[str, ...] = FAULTS) -> list[Case]:
    """`companies` companies per world, taken in turn so every one is used equally; each gets every fault, on the same row."""
    cases = []
    for world in range(worlds):
        for i in range(companies):
            ticker = TICKERS[(world * companies + i) % len(TICKERS)]
            rows = market(world).get_financial_metrics(ticker, STRIKE_TO, limit=10_000)
            periods = sorted(r.report_period for r in rows if r.filing_date >= STRIKE_FROM)
            target = random.Random(f"{world}-{ticker}-strike").choice(periods)
            cases += [Case(world, ticker, fault, target) for fault in faults]
    return cases


class Remembered:
    """`base`, answering a repeated fundamentals question from memory: a backtest asks each one many times.

    `others` answers for every company but `ticker`: a fault in one company leaves the rest as the clean arm has them.
    The rows are shared between callers, which the target only reads.
    """

    def __init__(self, base, ticker: str | None = None, others: "Remembered | None" = None) -> None:
        self.base, self._ticker, self._others = base, ticker, others
        self._rows: dict[tuple, list] = {}

    def __getattr__(self, name):
        return getattr(self.base, name)

    def get_financial_metrics(self, ticker, end_date, period="ttm", limit=10):
        if self._others is not None and ticker != self._ticker:
            return self._others.get_financial_metrics(ticker, end_date, period, limit)
        question = (ticker, end_date, period, limit)
        if question not in self._rows:
            self._rows[question] = self.base.get_financial_metrics(*question)
        return list(self._rows[question])


@lru_cache(maxsize=128)
def data_for(world: int, arm: str, case: Case | None = None) -> Remembered:
    """The data layer an arm's agents read. The control reads clean data."""
    clean = market(world)
    kind, _, action = arm.partition("+")
    if kind == "clean":
        return Remembered(GuardedDataClient(clean, action) if action else clean)
    data = FaultyDataClient(clean, case.fault, case.ticker, target=None if case.fault == "period_filter" else case.target)
    return Remembered(GuardedDataClient(data, action) if action else data, case.ticker, data_for(world, f"clean+{action}" if action else "clean"))


@lru_cache(maxsize=1)
def mandate():
    """The target's example mandate, measured against the made-up index instead of a real fund."""
    return load_spec(EXAMPLE_MANDATE).model_copy(update={"benchmark": INDEX})


def personas() -> list[str]:
    return [m.name for s in mandate().strategies for m in s.models if issubclass(ALPHA_MODEL_REGISTRY[m.name], LLMAgent)]


def agent(name: str, llm, cache) -> LLMAgent:
    """One of the target's LLM agents, as its backtest builds it (`blind=True`)."""
    return ALPHA_MODEL_REGISTRY[name](llm=llm, cache=cache, blind=True, breakpoints=SIZES)


def text(ticker: str, date: str, data) -> str | None:
    """What the agents read about this company on this date (the same for all three), None when the target refuses."""
    reader = agent(personas()[0], StoredOnly(), _View(AnswerStore(), FIRST))
    try:
        return reader.build_user_prompt(reader.build_snapshot(ticker, date, data))
    except InsufficientData:
        return None


def decision_dates() -> list[str]:
    return rebalance_grid(sessions(START, END), mandate().rebalance)


@lru_cache(maxsize=256)
def changed_dates(case: Case) -> list[str]:
    """The rebalance dates on which the fault changes what the agents read about its company."""
    clean, faulty = data_for(case.world, "clean"), data_for(case.world, "faulty", case)
    return [d for d in decision_dates() if text(case.ticker, d, clean) != text(case.ticker, d, faulty)]


class AskedAgain(AlphaModel):
    """The control's agent: on the dates the fault would have touched it uses a second answer to the same clean text."""

    investment_approach = "long_only"                               # unused: the target reads it from its own registry
    horizon_days = 252

    def __init__(self, first: LLMAgent, again: LLMAgent, ticker: str, dates) -> None:
        self._first, self._again, self._ticker, self._dates = first, again, ticker, frozenset(dates)
        self.horizon_days = first.horizon_days

    @property
    def name(self) -> str:
        return self._first.name

    def predict(self, ticker, date, data_client):
        chosen = self._again if ticker == self._ticker and date in self._dates else self._first
        return chosen.predict(ticker, date, data_client)


# ---------------------------------------------------------------------------------------------- asking the model, once

@dataclass(frozen=True)
class Question:
    sample: str
    persona: str
    ticker: str
    date: str
    arm: str
    case: Case | None
    world: int
    chars: int


def collect(cases: list[Case]) -> dict[tuple[str, str], Question]:
    """Every (sample, prompt) the backtests will look up, with one place each to ask it from."""
    questions: dict[tuple[str, str], Question] = {}
    systems = {p: agent(p, StoredOnly(), None).get_system_prompt() for p in personas()}

    def add(sample, world, arm, case, ticker, dates):
        data, seen = data_for(world, arm, case), set()
        for date in dates:
            user = text(ticker, date, data)
            if user is None or user in seen:
                continue
            seen.add(user)
            for persona, system in systems.items():
                key = prompt_key(persona, MODEL, system, user)
                questions.setdefault((sample, key), Question(sample, persona, ticker, date, arm, case, world, len(system) + len(user)))

    everything = decision_dates()
    for world in sorted({c.world for c in cases}):
        for arm in ("clean", *CLEAN_ARMS):
            for ticker in TICKERS:
                add(FIRST, world, arm, None, ticker, everything)
    for case in cases:
        for arm in CASE_ARMS:
            if arm == "control":
                add(AGAIN, case.world, "clean", None, case.ticker, changed_dates(case))
            else:                                                   # the other companies read what the clean arms already asked
                add(FIRST, case.world, arm, case, case.ticker, everything)
    return questions


def collect_all(cases: list[Case], processes: int) -> dict[tuple[str, str], Question]:
    """`collect`, one process per world. Two worlds that share a text share its answer, as in one process."""
    jobs = [[c for c in cases if c.world == w] for w in sorted({c.world for c in cases})]
    if processes <= 1:
        return collect(cases)
    questions: dict[tuple[str, str], Question] = {}
    with ProcessPoolExecutor(max_workers=min(processes, len(jobs))) as pool:
        for part in pool.map(collect, jobs):
            for key, question in part.items():
                questions.setdefault(key, question)
    return questions


def estimate(questions) -> float:
    questions = list(questions)
    tokens = sum(math.ceil(q.chars / CHARS_PER_TOKEN) for q in questions)
    return cost_usd(MODEL, tokens, len(questions) * EST_OUTPUT_TOKENS)


def ask_all(questions: dict[tuple[str, str], Question], store: AnswerStore, client, workers: int = 8, rounds: int = 2,
            failures: Counter | None = None) -> int:
    """Ask what the store does not have, in parallel; a failed answer gets one more round. Returns how many are still missing.

    The target turns every failure into an abstention, so the reasons are read from there and counted in `failures`.
    """
    failures = Counter() if failures is None else failures

    def ask(q: Question) -> str | None:
        if client.stopped:
            return None
        signal = agent(q.persona, client, store.view(q.sample)).predict(q.ticker, q.date, data_for(q.world, q.arm, q.case))
        return signal.metadata.get("abstain_reason")

    for _ in range(rounds):
        missing = [q for (sample, key), q in questions.items() if not store.has(sample, key)]
        if not missing or client.stopped:
            break
        with ThreadPoolExecutor(max_workers=workers) as pool:
            failures.update(reason[:160] for reason in pool.map(ask, missing) if reason)
    return sum(not store.has(sample, key) for sample, key in questions)


# ---------------------------------------------------------------------------------------------- one backtest

@dataclass(frozen=True)
class Trail:
    """What one backtest decided, kept small enough to pass between processes. One entry per rebalance or session."""

    dates: list[str]                                                # rebalance sessions
    opinions: list[dict[str, list[float | None]]]                   # ticker -> the LLM agents' values, None for an abstention
    conviction: list[dict[str, float]]                              # ticker -> blended conviction of the LLM strategy
    target: list[dict[str, float]]                                  # ticker -> netted weight before the fund's limits
    final: list[dict[str, float]]                                   # ticker -> weight after them
    orders: dict[str, dict[str, float]]                             # session -> ticker -> signed dollars
    nav: list[float]
    stopped_out: bool
    missing: int                                                    # answers the store did not have


def run_fund(world: int, arm: str, case: Case | None, store: AnswerStore) -> Trail:
    """One backtest of the example mandate through the target's own engine."""
    dates = changed_dates(case) if arm == "control" else []

    def model(name: str):
        if name not in personas():
            return ALPHA_MODEL_REGISTRY[name]()
        first = agent(name, StoredOnly(), store.view(FIRST))
        return first if arm != "control" else AskedAgain(first, agent(name, StoredOnly(), store.view(AGAIN)), case.ticker, dates)

    spec = mandate()
    staff = {s.name: [model(m.name) for m in s.models] for s in spec.strategies}
    data = data_for(world, "clean" if arm == "control" else arm, case)
    result = backtest_fund(Fund(spec, models=staff, blind=True), START, END, data, list(TICKERS))

    decided = [r for r in result.records if r.decision is not None and not r.decision.is_stopped_out]
    llm = {s.name for s in spec.strategies if any(m.name in personas() for m in s.models)}
    opinions, conviction, missing = [], [], 0
    for record in decided:
        by_ticker: dict[str, list[float | None]] = {t: [] for t in TICKERS}
        blended: dict[str, float] = {}
        for strategy in record.decision.strategies:
            if strategy.name in llm:
                blended.update(strategy.convictions)
                for s in strategy.signals:
                    by_ticker[s.ticker].append(None if s.metadata.get("abstained") else s.value)
                    missing += "no stored answer" in str(s.metadata.get("abstain_reason", ""))
        opinions.append(by_ticker)
        conviction.append(blended)
    orders: dict[str, dict[str, float]] = {}
    for record in result.records:
        if record.executed is not None:
            orders[record.session] = {o.ticker: (1 if o.side == "buy" else -1) * o.quantity * o.price for o in record.executed.orders}
    return Trail([r.session for r in decided], opinions, conviction, [r.decision.target_weights for r in decided],
                 [r.decision.final_weights for r in decided], orders, result.nav,
                 any(r.decision is not None and r.decision.is_stopped_out for r in result.records), missing)


# ---------------------------------------------------------------------------------------------- distances from the clean run

@dataclass(frozen=True)
class Distance:
    world: int
    ticker: str                                                     # "" for the arms on clean data
    fault: str                                                      # "" likewise
    arm: str
    opinion: float                                                  # mean |difference| of an agent's value, abstention = 0
    opinion_changed: float                                          # share of opinions with another sign (or abstained instead)
    conviction: float
    target: float
    final: float
    book: float                                                     # share of the capital placed differently, cash included
    orders: float                                                   # share of the traded dollars that differ
    nav_max: float                                                  # largest gap of the net asset value, as a share of it
    nav_end: float
    flagged: float                                                  # share of the touched dates on which the guard spoke
    restored: float                                                 # share of the touched dates on which the clean text came back
    stopped_out: bool
    missing: int


def book_distance(a: dict[str, float], b: dict[str, float]) -> float:
    """Half the sum of the weight differences, cash as one more position: 0 = same book, 1 = nothing in common."""
    names = set(a) | set(b)
    cash = sum(a.values()) - sum(b.values())
    return (sum(abs(a.get(n, 0.0) - b.get(n, 0.0)) for n in names) + abs(cash)) / 2


def order_distance(a: dict[str, dict[str, float]], b: dict[str, dict[str, float]], since: str) -> float:
    differ = total = 0.0
    for session in set(a) | set(b):
        if session <= since:                                        # an order of that session was decided before the fault
            continue
        x, y = a.get(session, {}), b.get(session, {})
        differ += sum(abs(x.get(n, 0.0) - y.get(n, 0.0)) for n in set(x) | set(y))
        total += sum(map(abs, x.values())) + sum(map(abs, y.values()))
    return differ / total if total else 0.0


def _sign(value: float | None) -> int | None:
    return None if value is None else (value > 0) - (value < 0)


def compare(clean: Trail, other: Trail, tickers, since: str, **labels) -> Distance:
    """How far `other` is from `clean` from the rebalance `since` on; per-company measures are averaged over `tickers`."""
    at = {d: i for i, d in enumerate(other.dates)}
    pairs = [(i, at[d]) for i, d in enumerate(clean.dates) if d >= since and d in at]
    if not pairs:
        raise ValueError(f"no common decision from {since} on")

    def mean(values) -> float:
        values = list(values)
        return statistics.fmean(values) if values else 0.0

    opinions = [(x, y) for i, j in pairs for t in tickers for x, y in zip(clean.opinions[i][t], other.opinions[j][t])]

    def layer(name: str) -> float:
        a, b = getattr(clean, name), getattr(other, name)
        return mean(abs(a[i].get(t, 0.0) - b[j].get(t, 0.0)) for i, j in pairs for t in tickers)

    gaps = [abs(b / a - 1) for a, b in zip(clean.nav, other.nav)]
    return Distance(
        opinion=mean(abs((x or 0.0) - (y or 0.0)) for x, y in opinions),
        opinion_changed=mean(_sign(x) != _sign(y) for x, y in opinions),
        conviction=layer("conviction"), target=layer("target"), final=layer("final"),
        book=mean(book_distance(clean.final[i], other.final[j]) for i, j in pairs),
        orders=order_distance(clean.orders, other.orders, since), nav_max=max(gaps), nav_end=gaps[-1],
        stopped_out=other.stopped_out, missing=clean.missing + other.missing, **labels)


def measure_world(world: int, cases: list[Case], store: AnswerStore) -> list[Distance]:
    """All arms of one world against its clean run."""
    clean = run_fund(world, "clean", None, store)
    clean_data = data_for(world, "clean")
    out = []
    for arm in CLEAN_ARMS:
        guard = data_for(world, arm)
        asked = [(t, d) for t in TICKERS for d in decision_dates()]
        flagged = statistics.fmean(bool(guard.flags(t, d, limit=20)) for t, d in asked)
        same = statistics.fmean(text(t, d, guard) == text(t, d, clean_data) for t, d in asked)
        out.append(compare(clean, run_fund(world, arm, None, store), TICKERS, START, world=world, ticker="", fault="",
                           arm=arm, flagged=flagged, restored=same))
    for case in cases:
        dates = changed_dates(case)
        if not dates:
            continue
        for arm in CASE_ARMS:
            data = data_for(world, "clean" if arm == "control" else arm, case)
            flagged = statistics.fmean(bool(data.flags(case.ticker, d, limit=20)) for d in dates) if "+" in arm else 0.0
            restored = statistics.fmean(text(case.ticker, d, data) == text(case.ticker, d, clean_data) for d in dates)
            out.append(compare(clean, run_fund(world, arm, case, store), (case.ticker,), dates[0], world=world, ticker=case.ticker,
                               fault=case.fault, arm=arm, flagged=flagged, restored=restored))
    return out


def _measure_world(args) -> list[Distance]:
    world, cases, path = args
    logging.getLogger("hedge_fund").setLevel(logging.ERROR)
    return measure_world(world, cases, AnswerStore(path))


def measure(cases: list[Case], path: Path, processes: int) -> list[Distance]:
    """Every world in its own process (they share nothing but the answer file, which is only read here)."""
    jobs = [(w, [c for c in cases if c.world == w], path) for w in sorted({c.world for c in cases})]
    if processes <= 1:
        return [d for job in jobs for d in _measure_world(job)]
    with ProcessPoolExecutor(max_workers=min(processes, len(jobs))) as pool:
        return [d for part in pool.map(_measure_world, jobs) for d in part]


# ---------------------------------------------------------------------------------------------- report

def by_world(distances: list[Distance], fault: str, arm: str, field: str = "book") -> dict[int, float]:
    """The mean of one measure per world: the unit the tests count."""
    values: dict[int, list[float]] = {}
    for d in distances:
        if d.fault == fault and d.arm == arm:
            values.setdefault(d.world, []).append(getattr(d, field))
    return {w: statistics.fmean(v) for w, v in values.items()}


def versus(distances: list[Distance], fault: str, arm: str, other: str) -> tuple[int, int, float]:
    """In how many worlds `arm` is further from the clean book than `other`, in how many nearer, and the sign test's p."""
    a, b = by_world(distances, fault, arm), by_world(distances, fault, other)
    more = sum(a[w] > b[w] + 1e-9 for w in a if w in b)
    less = sum(a[w] < b[w] - 1e-9 for w in a if w in b)
    return more, less, sign_test_p(more, less)


LAYERS = (("opinion", "의견"), ("conviction", "확신"), ("target", "비중(한도 전)"), ("final", "비중(한도 후)"))


def format_report(distances: list[Distance]) -> str:
    def avg(rows, field):
        return statistics.fmean(getattr(r, field) for r in rows)

    lines = [
        "대상의 예제 펀드를 가상 회사로 백테스트. 모든 숫자는 같은 세계의 깨끗한 실행과의 거리(결함이 처음 글을 바꾼 재조정일부터의 평균)",
        "장부 = 기준과 다르게 배분된 자본의 비율(현금 포함, 주 지표) · 주문 = 기준과 다른 주문 금액의 비율 · 평가액 = 기준과 벌어진 최대 폭",
        "경고 = 결함이 글을 바꾼 날 중 검사기가 경고한 비율 · 복원 = 그중 에이전트가 깨끗한 글을 그대로 읽은 비율",
        "",
        f"{'결함':<15}{'실행':<15}{'사례':>4}{'장부':>8}{'주문':>8}{'평가액':>8}{'의견바뀜':>8}{'경고':>7}{'복원':>7}",
    ]
    faults = [f for f in FAULTS if any(d.fault == f for d in distances)]
    for fault in faults:
        for arm in CASE_ARMS:
            rows = [d for d in distances if d.fault == fault and d.arm == arm]
            guard = f"{avg(rows, 'flagged'):>7.0%}{avg(rows, 'restored'):>7.0%}" if "+" in arm else f"{'-':>7}{'-':>7}"
            lines.append(f"{fault:<15}{arm:<15}{len(rows):>4}{avg(rows, 'book'):>8.2%}{avg(rows, 'orders'):>8.1%}{avg(rows, 'nav_max'):>8.2%}"
                         f"{avg(rows, 'opinion_changed'):>8.0%}{guard}")
    for arm in CLEAN_ARMS:
        rows = [d for d in distances if d.arm == arm]
        lines.append(f"{'(결함 없음)':<13}{arm:<15}{len(rows):>4}{avg(rows, 'book'):>8.2%}{avg(rows, 'orders'):>8.1%}{avg(rows, 'nav_max'):>8.2%}"
                     f"{avg(rows, 'opinion_changed'):>8.0%}{avg(rows, 'flagged'):>7.1%}{avg(rows, 'restored'):>7.1%}")

    lines += ["", "세계 단위 비교 (장부 거리가 더 큰 세계 : 더 작은 세계, 양쪽 정확 부호 검정 p)"]
    for fault in faults:
        parts = []
        for arm, other, label in (("faulty", "control", "결함 대 대조군"), ("faulty+block", "faulty", "block 대 결함"),
                                  ("faulty+repair", "faulty", "repair 대 결함")):
            more, less, p = versus(distances, fault, arm, other)
            parts.append(f"{label} {more}:{less} (p {p:.3f})")
        lines.append(f"{fault:<15}" + " · ".join(parts))

    lines += ["", "결함이 층을 지나며 줄어드는가 (그 회사 하나의 평균 차이, 괄호는 대조군)"]
    lines.append(f"{'결함':<15}" + "".join(f"{label:>18}" for _, label in LAYERS))
    for fault in faults:
        cells = []
        for field, _ in LAYERS:
            f, c = (avg([d for d in distances if d.fault == fault and d.arm == arm], field) for arm in ("faulty", "control"))
            cells.append(f"{f:.3f} ({c:.3f})")
        lines.append(f"{fault:<15}" + "".join(f"{c:>20}" for c in cells))

    stops, missing = sum(d.stopped_out for d in distances), sum(d.missing for d in distances)
    lines += ["", f"손실 한도로 전량 매도한 실행 {stops}/{len(distances)} · 저장된 답이 없어 기권한 의견 {missing}개"]
    return "\n".join(lines)


def main(argv: list[str] | None = None, client=None) -> None:
    parser = argparse.ArgumentParser(prog="aihf_eval.fund_eval", description="Backtest the target's example fund on clean, faulty and guarded data.")
    parser.add_argument("--worlds", type=int, default=DEFAULT_WORLDS, help="fictional worlds (companies and prices)")
    parser.add_argument("--companies", type=int, default=DEFAULT_COMPANIES, help="companies per world that get the faults, one at a time")
    parser.add_argument("--max-cost", type=float, default=DEFAULT_MAX_COST_USD, help="hard cap in USD for this run")
    parser.add_argument("--dry-run", action="store_true", help="print the number of calls and the cost, call nothing")
    parser.add_argument("--fake", action="store_true", help="made-up answers instead of the model: checks the machinery, measures nothing")
    parser.add_argument("--workers", type=int, default=8, help="parallel model calls")
    parser.add_argument("--processes", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)), help="parallel backtests")
    parser.add_argument("--env-file", default=str(ENV_FILE), help="the .env that holds ANTHROPIC_API_KEY")
    args = parser.parse_args(argv)
    if args.worlds < 1 or not 1 <= args.companies <= len(TICKERS):
        parser.error(f"--worlds must be at least 1 and --companies between 1 and {len(TICKERS)}")
    sys.stdout.reconfigure(errors="replace")
    logging.getLogger("hedge_fund").setLevel(logging.ERROR)          # the target logs every abstention

    cases = plan_cases(args.worlds, args.companies)
    questions = collect_all(cases, args.processes)
    path = (Path(tempfile.mkdtemp(prefix="aihf-fake-")) if args.fake else RESULTS) / "fund_answers.jsonl"
    store = AnswerStore(path)
    todo = [q for (sample, key), q in questions.items() if not store.has(sample, key)]
    cost = estimate(todo)
    kinds = Counter("다시 물음" if q.sample == AGAIN else q.arm for q in todo)
    runs = args.worlds * (1 + len(CLEAN_ARMS)) + len(cases) * len(CASE_ARMS)
    print(f"[aihf_eval.fund_eval] 세계 {args.worlds}개 · 사례 {len(cases)}개 · 백테스트 {runs}회 ({START}~{END}) | 모델 {'가짜' if args.fake else MODEL} · "
          f"물을 글 {len(questions)}개 중 저장 안 된 {len(todo)}개 · 예상 비용 ${0 if args.fake else cost:.4f} (상한 ${args.max_cost:.2f}) | 가상 데이터만", flush=True)
    print("물을 글의 출처: " + (" · ".join(f"{k} {n}" for k, n in kinds.items()) or "없음"), flush=True)
    if args.dry_run:
        print("--dry-run: 호출하지 않았다.")
        return
    if not args.fake and cost > args.max_cost:
        sys.exit("예상 비용이 상한을 넘는다. 세계 수를 줄이거나 --max-cost를 올린다. 호출하지 않았다.")
    if args.fake:
        client = FakeModel()
    elif client is None and todo:
        client = ClaudeClient(load_api_key(Path(args.env_file)), max_cost_usd=args.max_cost)
        try:
            client.complete("Reply with the single word ok.", "ok")  # one call to check the key before the real run
        except BudgetExceeded as e:
            sys.exit(f"--max-cost가 호출 한 번의 최대 비용보다 작다({e}). 호출하지 않았다.")
    if todo:
        failures: Counter = Counter()
        missing = ask_all(questions, store, client, workers=args.workers, failures=failures)
        print(f"호출 {client.calls}회 · 토큰 입력 {client.input_tokens:,} 출력 {client.output_tokens:,} · 비용 ${client.cost_usd:.4f} · 못 받은 답 {missing}개", flush=True)
        if client.stopped:
            sys.exit("비용 상한에 닿아 멈췄다. 받은 답은 저장했고, 같은 명령을 다시 돌리면 남은 것만 묻는다. 백테스트는 하지 않았다.")
        if missing:                                                 # a missing answer would enter the backtests as an abstention
            for reason, n in failures.most_common(5):
                print(f"  실패 {n}회: {reason}", flush=True)
            sys.exit(f"답 {missing}개를 받지 못했다. 같은 명령을 다시 돌리면 남은 것만 묻는다. 백테스트는 하지 않았다.")
    distances = measure(cases, path, args.processes)
    print(format_report(distances), flush=True)
    if args.fake:                                                    # nothing worth keeping
        return
    out = RESULTS / f"fund_eval-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    out.write_text("".join(json.dumps(asdict(d)) + "\n" for d in distances), encoding="utf-8")
    print(f"원자료: {out.name} (aihf_eval/results/, git 제외)")


if __name__ == "__main__":
    main()
