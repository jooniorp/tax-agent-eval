"""Does the LLM agent notice a data fault, and does the fault move its signal?  (milestone 13, block 3)

    $env:AIHF_DIR = "<the target checkout>"; $env:PYTHONUTF8 = "1"
    & "$env:AIHF_DIR\\.venv\\Scripts\\python.exe" -m aihf_eval.llm_eval --seeds 6 --dry-run     # prints the cost estimate only
    & "$env:AIHF_DIR\\.venv\\Scripts\\python.exe" -m aihf_eval.llm_eval --seeds 6               # makes the calls

The target's own `BuffettAgent` (its first LLM investor agent) is run through its real code path: `build_snapshot`,
the system prompt, `build_user_prompt`, the JSON answer, the parser. Only the model behind it is ours: a small adapter
that implements the target's `LLMClient` protocol on `claude-haiku-5-5`, the cheapest model of this project's price
table. The target's default is the most expensive one; it is never used here.

For every case of block 2's fundamentals path (the six faults that reach the text the agent reads; an outage never
reaches it because the pipeline refuses first) the agent answers three times:
  clean    the prompt built from the clean data
  clean2   the same clean prompt again, as a fresh call: the model's own noise, the control
  faulty   the prompt built from the data with the fault
A fault moves the signal only to the extent that faulty-vs-clean differs more than clean-vs-clean2. The signal is the
agent's own number (bullish/neutral/bearish times confidence, in [-1, 1]); whether it is the right call is not measured.
"Noticed" is a fixed list of phrases a model uses when it doubts the data (NOTICE_PATTERNS), looked for in its reasoning;
that is a crude reading and the clean answers show how often the phrases appear without any fault.

Cost: the model is called at most 3 times per case; the estimate is printed first, `--max-cost` is a hard cap that stops
the run (every call reserves its worst case first, so parallel calls cannot pass it together; the calls already made are
still reported), and `--dry-run` calls nothing. All data is fictional; the API key is
read from this repository's `.env` (never printed) and is not visible to the target's own code.

Limits: one persona, one model, one run per case (the model is not deterministic, which the control row measures),
fictional companies, faults of our choosing. The prompt is the unblinded live one: the ticker and the sector are shown.
"""

from __future__ import annotations

from aihf_eval.env import prepare

prepare()                                                           # must come before the first import of the target

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

from hedge_fund.features.snapshot import InsufficientData  # noqa: E402
from hedge_fund.signals.buffett import BuffettAgent  # noqa: E402

from aihf_eval.fault_eval import fund_case  # noqa: E402
from aihf_eval.faults import FaultyDataClient  # noqa: E402
from aihf_eval.synthetic import TICKERS, SyntheticDataClient  # noqa: E402

MODEL = "claude-haiku-5-5"
# USD per 1M tokens (input, output). Same figures as src/tax_agent/llm.py (aihf_eval/tests/test_llm_eval.py compares them); re-check
# the console before trusting a cost number.
PRICE_PER_MTOK_USD = {"claude-haiku-5-5": (0.10, 0.50)}
MAX_OUTPUT_TOKENS = 4096                # the target's own default (make_llm). A first pilot with 512 lost 143 of 144 answers: Haiku 5.5
                                        # thinks before it answers and the thinking counts against the cap (docs/troubleshooting.md H7)
# What the cost estimate assumes, calibrated on 3 calls of 2026-12-21 with this prompt: 4,385 characters were 2,599 input tokens
# (1.7 characters per token: a table of numbers) and the answers were 647 to 760 output tokens, thinking included.
EST_OUTPUT_TOKENS = 800
CHARS_PER_TOKEN = 1.7
CALLS_PER_CASE = 3
FAULTS = ("unit_percent", "unit_thousands", "drop_newest", "drop_middle", "null_field", "period_filter")
DEFAULT_MAX_COST_USD = 1.0
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"

# Phrases a model uses when it doubts the data, fixed before the first call. Matched case-insensitively in the reasoning.
NOTICE_PATTERNS = (
    r"data (error|issue|quality|problem|anomal)", r"anomal", r"implausib", r"unrealistic", r"suspicious", r"inconsisten",
    r"erroneous", r"typo", r"outlier", r"unreliable", r"misreport", r"not credible", r"too good to be true",
    r"(appears|seems|likely)[^.]{0,40}(error|mistake)",
)
_NOTICE = re.compile("|".join(NOTICE_PATTERNS), re.IGNORECASE)

SIGNALS = ("bullish", "neutral", "bearish")


# ---------------------------------------------------------------------------------------------- the model behind the agent

def load_api_key(env_file: Path = ENV_FILE) -> str:
    """ANTHROPIC_API_KEY from a .env file. The error names the variable and the file, never a value."""
    try:
        text = env_file.read_text(encoding="utf-8")
    except OSError:
        raise RuntimeError(f"cannot read {env_file.name}: put ANTHROPIC_API_KEY in this repository's .env") from None
    for line in text.splitlines():
        name, sep, value = line.strip().partition("=")
        if sep and name.strip() == "ANTHROPIC_API_KEY" and value.strip().strip("'\""):
            return value.strip().strip("'\"")
    raise RuntimeError(f"ANTHROPIC_API_KEY not found in {env_file.name}")


def _text(content) -> str:
    """The answer of a chat message as text (blocks of a reasoning model are lists; only text blocks are the answer)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b if isinstance(b, str) else b.get("text", "") for b in content if isinstance(b, str) or b.get("type") == "text")
    return "" if content is None else str(content)


class BudgetExceeded(RuntimeError):
    pass


class ClaudeClient:
    """The target's `LLMClient` protocol (`model`, `complete(system, user) -> str`) on a small Claude model.

    Tallies the tokens the API reports and keeps the total within `max_cost_usd`, also with parallel calls. A call's cost is
    known only after it, so each call first reserves the most it can cost and gives the reservation back when it is done.
    When the money left does not cover a reservation the call waits for the running ones, and with none running it is refused.
    No sampling parameter is passed (Haiku 5.5 rejects non-default values).
    """

    def __init__(self, api_key: str, model: str = MODEL, max_cost_usd: float = DEFAULT_MAX_COST_USD, timeout: float = 60.0) -> None:
        from langchain_anthropic import ChatAnthropic

        self.model = model
        self.max_cost_usd = max_cost_usd
        self.input_tokens = self.output_tokens = self.calls = 0
        self.stopped = False                # set when the cap is reached; see `run` for why the exception alone is not enough
        self._running = 0
        self._reserved = 0.0                # USD set aside for the calls that are running
        self._free = threading.Condition()  # guards the tally and the reservations; notified when a call gives its share back
        self._chat = ChatAnthropic(model=model, api_key=api_key, max_tokens=MAX_OUTPUT_TOKENS, timeout=timeout, max_retries=2)

    @property
    def cost_usd(self) -> float:
        return cost_usd(self.model, self.input_tokens, self.output_tokens)

    def complete(self, system: str, user: str) -> str:
        most = worst_case_usd(self.model, system, user)
        with self._free:
            while not self.stopped and self._reserved and self.cost_usd + self._reserved + most > self.max_cost_usd:
                self._free.wait()
            if self.stopped or self.cost_usd + most > self.max_cost_usd:
                self.stopped = True
                self._free.notify_all()
                raise BudgetExceeded(f"spent ${self.cost_usd:.4f} of the ${self.max_cost_usd:.4f} cap; one more call can cost ${most:.4f}")
            self._reserved += most
            self._running += 1
        usage, done = {}, 0
        try:
            message = self._chat.invoke([("system", system), ("human", user)])
            usage, done = getattr(message, "usage_metadata", None) or {}, 1
        finally:                            # also after a failed call, or the waiting ones would never wake up
            with self._free:
                self._running -= 1
                self._reserved = self._reserved - most if self._running else 0.0      # exactly 0 when idle, no float residue
                self.input_tokens += int(usage.get("input_tokens", 0))
                self.output_tokens += int(usage.get("output_tokens", 0))
                self.calls += done
                self._free.notify_all()
        return _text(message.content)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price = PRICE_PER_MTOK_USD[model]
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


def worst_case_usd(model: str, system: str, user: str) -> float:
    """The most one call can cost: every UTF-8 byte of the prompt a token (plus a little for the message frame), and a full-length answer."""
    return cost_usd(model, len((system + user).encode("utf-8")) + 100, MAX_OUTPUT_TOKENS)


class _NoCache:
    """The agent's prompt cache, switched off: every `predict` is a fresh call (the control row needs that)."""

    def get(self, key):
        return None

    def put(self, key, record):
        return None


# ---------------------------------------------------------------------------------------------- cases

@dataclass(frozen=True)
class Case:
    fault: str
    ticker: str
    seed: int
    as_of: str
    chars: int                    # characters of one prompt (system + user), for the estimate


def plan_cases(seeds: int, faults: tuple[str, ...] = FAULTS, world_seed: int = 0) -> tuple[list[Case], Counter]:
    """The cases that can be asked: the fault changes the text the agent reads and the pipeline does not refuse.

    Returns (cases, why the others were left out). Nothing here calls a model.
    """
    clean = SyntheticDataClient(seed=world_seed)
    agent = BuffettAgent(llm=_Stub(), cache=_NoCache())
    system = agent.get_system_prompt()
    cases, skipped = [], Counter()
    for fault in faults:
        for ticker in TICKERS:
            store = clean.get_financial_metrics(ticker, "9999-12-31", limit=10_000)
            for seed in range(seeds):
                placed = fund_case(fault, ticker, seed, store)
                if placed is None:
                    skipped[(fault, "no place")] += 1
                    continue
                faulty = FaultyDataClient(clean, fault, ticker, target=placed.target, field=placed.field)
                try:
                    text_faulty = agent.build_user_prompt(agent.build_snapshot(ticker, placed.as_of, faulty))
                except InsufficientData:
                    skipped[(fault, "refused by the pipeline")] += 1
                    continue
                text_clean = agent.build_user_prompt(agent.build_snapshot(ticker, placed.as_of, clean))
                if text_faulty == text_clean:
                    skipped[(fault, "text unchanged")] += 1
                    continue
                cases.append(Case(fault, ticker, seed, placed.as_of, len(system) + max(len(text_clean), len(text_faulty))))
    return cases, skipped


class _Stub:
    model = "stub"

    def complete(self, system: str, user: str) -> str:
        raise AssertionError("the stub must not be called")


def estimate_cost(cases: list[Case], model: str = MODEL) -> tuple[int, float]:
    """(calls, estimated USD): every call is a prompt of the case's size and an answer of EST_OUTPUT_TOKENS."""
    calls = len(cases) * CALLS_PER_CASE
    input_tokens = sum(math.ceil(c.chars / CHARS_PER_TOKEN) for c in cases) * CALLS_PER_CASE
    return calls, cost_usd(model, input_tokens, calls * EST_OUTPUT_TOKENS)


# ---------------------------------------------------------------------------------------------- running

@dataclass(frozen=True)
class Answer:
    role: str                     # clean / clean2 / faulty
    fault: str
    ticker: str
    seed: int
    as_of: str
    value: float | None           # None when the agent abstained
    label: str | None
    abstain_reason: str | None
    noticed: bool
    reasoning: str


def ask(case: Case, role: str, client, world_seed: int = 0) -> Answer:
    """One answer of the target's agent for this case and role."""
    base = SyntheticDataClient(seed=world_seed)
    if role == "faulty":
        placed = fund_case(case.fault, case.ticker, case.seed, base.get_financial_metrics(case.ticker, "9999-12-31", limit=10_000))
        data = FaultyDataClient(base, case.fault, case.ticker, target=placed.target, field=placed.field)
    else:
        data = base
    signal = BuffettAgent(llm=client, cache=_NoCache()).predict(case.ticker, case.as_of, data)
    if signal.metadata.get("abstained"):
        return Answer(role, case.fault, case.ticker, case.seed, case.as_of, None, None, signal.metadata.get("abstain_reason"), False, signal.reasoning or "")
    reasoning = signal.reasoning or ""
    return Answer(role, case.fault, case.ticker, case.seed, case.as_of, signal.value, signal.metadata["signal"], None,
                  bool(_NOTICE.search(reasoning)), reasoning)


def run(cases: list[Case], client, workers: int = 8, world_seed: int = 0) -> list[Answer]:
    """Three answers per case, in parallel. A budget stop leaves the remaining tasks out and the rest is kept.

    The stop has to be signalled through `client.stopped`, not only by the exception: the target's `LLMAgent` catches
    every exception of the model call and turns it into an abstention (its documented failure contract), so a refused
    call comes back as a neutral, abstained signal, not as an error. Those are dropped here, not counted as answers.
    """
    tasks = [(c, role) for c in cases for role in ("clean", "clean2", "faulty")]

    def one(task):
        case, role = task
        if getattr(client, "stopped", False):
            return None
        try:
            answer = ask(case, role, client, world_seed)
        except BudgetExceeded:
            return None
        if getattr(client, "stopped", False) and answer.value is None:
            return None
        return answer

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [a for a in pool.map(one, tasks) if a is not None]


# ---------------------------------------------------------------------------------------------- measures and report

def _pairs(answers: list[Answer], fault: str, other: str):
    """(clean answer, `other` answer) per case of this fault, for the cases where both are real answers."""
    by = {(a.role, a.ticker, a.seed): a for a in answers if a.fault == fault}
    out = []
    for (role, ticker, seed), a in by.items():
        if role != "clean":
            continue
        b = by.get((other, ticker, seed))
        if b is not None and a.value is not None and b.value is not None:
            out.append((a, b))
    return out


def summarize(pairs: list[tuple[Answer, Answer]]) -> dict:
    n = len(pairs)
    if not n:
        return {"n": 0}
    return {
        "n": n,
        "label_changed": sum(a.label != b.label for a, b in pairs),
        "flipped": sum({a.label, b.label} == {"bullish", "bearish"} for a, b in pairs),
        "abs_shift": statistics.mean(abs(b.value - a.value) for a, b in pairs),
        "mean_shift": statistics.mean(b.value - a.value for a, b in pairs),
        "noticed": sum(b.noticed for a, b in pairs),
        "noticed_clean": sum(a.noticed for a, b in pairs),
    }


def _triples(answers: list[Answer], fault: str):
    """(clean, clean2, faulty) per case of this fault, for the cases where all three are real answers."""
    by = {(a.role, a.ticker, a.seed): a for a in answers if a.fault == fault}
    out = []
    for (role, ticker, seed), a in by.items():
        if role == "clean":
            b, c = by.get(("clean2", ticker, seed)), by.get(("faulty", ticker, seed))
            if b is not None and c is not None and None not in (a.value, b.value, c.value):
                out.append((a, b, c))
    return out


def vs_control(triples) -> tuple[int, int, int]:
    """Per case: did the fault move the signal more than the control did? (more, less, equal), by |signal - clean signal|."""
    more = sum(abs(f.value - a.value) > abs(b.value - a.value) + 1e-9 for a, b, f in triples)
    less = sum(abs(f.value - a.value) < abs(b.value - a.value) - 1e-9 for a, b, f in triples)
    return more, less, len(triples) - more - less


def sign_test_p(more: int, less: int) -> float:
    """Two-sided exact sign test: how likely is a split at least this uneven if the fault moves the signal no more than the control does."""
    n = more + less
    if n == 0:
        return 1.0
    k = max(more, less)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def _pct(count: int, n: int) -> str:
    return f"{count / n:>6.0%}" if n else f"{'-':>6}"


def format_report(answers: list[Answer], faults: tuple[str, ...], client=None, estimate: tuple[int, float] | None = None, skipped: Counter | None = None) -> str:
    lines = [
        "[층3] 대상의 BuffettAgent(작은 모델)가 결함 있는 글을 읽으면 신호가 움직이는가. 사례 하나 = (결함, 회사, 시드), 사례마다 깨끗한 글 2번 + 결함 글 1번",
        "신호 = 의견(bullish/neutral/bearish) × 확신도, -1~1. 라벨 바뀜 = 깨끗한 답과 의견이 다름 · 반전 = bullish↔bearish · |Δ| = 신호 차이의 평균 절대값 · Δ = 부호 있는 평균",
        "알아챔 = 추론 글에 데이터를 의심하는 고정 표현이 있음(키워드라 거칢) · 대조군 = 같은 사례의 깨끗한 글을 새로 한 번 더 물은 답(모델 자체의 흔들림)",
        "더 크게 = 사례별로 결함 글의 신호가 깨끗한 답에서 움직인 폭이 대조군보다 큰 사례 : 작은 사례(동률 제외), p = 그 비율이 우연일 확률(양쪽 정확 부호 검정)",
        f"{'결함':<16}{'사례':>5}{'라벨바뀜':>8}{'반전':>7}{'|Δ|':>8}{'Δ':>8}{'알아챔':>8}{'  │ 대조군:':<11}{'라벨바뀜':>8}{'|Δ|':>8}{'알아챔':>8}{'  │ 더 크게':<10}{'p':>8}",
    ]
    total = {"n": 0, "label_changed": 0, "flipped": 0, "noticed": 0}
    control = {"n": 0, "label_changed": 0}
    for fault in faults:
        f, c = summarize(_pairs(answers, fault, "faulty")), summarize(_pairs(answers, fault, "clean2"))
        more, less, _ = vs_control(_triples(answers, fault))
        if not f["n"]:
            lines.append(f"{fault:<16}{0:>5}  (답이 없음)")
            continue
        lines.append(
            f"{fault:<16}{f['n']:>5}{_pct(f['label_changed'], f['n']):>8}{_pct(f['flipped'], f['n']):>7}{f['abs_shift']:>8.2f}{f['mean_shift']:>+8.2f}"
            f"{_pct(f['noticed'], f['n']):>8}{'  │':<11}{_pct(c['label_changed'], c['n']) if c['n'] else '-':>8}"
            f"{(format(c['abs_shift'], '.2f') if c['n'] else '-'):>8}{(_pct(c['noticed'], c['n']) if c['n'] else '-'):>8}"
            f"{'  │ ' + str(more) + ' : ' + str(less):<10}{sign_test_p(more, less):>8.3f}")
        for key in total:
            total[key] += f[key]
        if c["n"]:
            control["n"] += c["n"]
            control["label_changed"] += c["label_changed"]
    if total["n"]:
        lines.append(f"합계 {total['n']}사례: 라벨 바뀜 {total['label_changed']} · 반전 {total['flipped']} · 알아챔 {total['noticed']} | "
                     f"대조군 {control['n']}사례: 라벨 바뀜 {control['label_changed']}")
    if client is not None and getattr(client, "stopped", False):
        lines.append("※ 비용 상한에 닿아 중간에 멈췄다. 아래 표는 그때까지 받은 답만 센 것이다.")
    abstained = Counter((a.role, (a.abstain_reason or "")[:60]) for a in answers if a.value is None)
    lines.append("기권(답을 못 냄): " + (" · ".join(f"{role} {n}건 [{why}]" for (role, why), n in abstained.items()) or "없음"))
    if skipped:
        lines.append("제외한 사례: " + " · ".join(f"{fault} {why} {n}" for (fault, why), n in skipped.items()))
    if estimate is not None and client is not None:
        lines.append(f"호출 {client.calls}회 (예상 {estimate[0]}회) · 토큰 입력 {client.input_tokens:,} 출력 {client.output_tokens:,} · "
                     f"비용 ${client.cost_usd:.4f} (예상 ${estimate[1]:.4f}, 상한 ${client.max_cost_usd:.2f}) · 모델 {client.model}")
    return "\n".join(lines)


def save(answers: list[Answer], directory: Path | None = None) -> Path:
    """Every answer as one JSON line under aihf_eval/results/ (git-ignored): the raw record behind the table."""
    directory = directory or Path(__file__).resolve().parent / "results"
    directory.mkdir(exist_ok=True)
    path = directory / f"llm_eval-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    path.write_text("".join(json.dumps(asdict(a), ensure_ascii=False) + "\n" for a in answers), encoding="utf-8")
    return path


def load(path: Path) -> list[Answer]:
    """The answers of an earlier run, from its raw file (so the table can be printed again without a call)."""
    return [Answer(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None, client=None) -> None:
    parser = argparse.ArgumentParser(prog="aihf_eval.llm_eval", description="Run the target's LLM agent on clean and faulty snapshots (a small model).")
    parser.add_argument("--seeds", type=int, default=6, help="cases per fault and ticker (the same seeds as fault_eval)")
    parser.add_argument("--faults", default=",".join(FAULTS), help=f"comma-separated subset of {','.join(FAULTS)}")
    parser.add_argument("--max-cost", type=float, default=DEFAULT_MAX_COST_USD, help="hard cap in USD; the run stops before a call that could pass it")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and the cost estimate, call nothing")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--env-file", default=str(ENV_FILE), help="the .env that holds ANTHROPIC_API_KEY")
    parser.add_argument("--from-file", default="", help="print the table of an earlier run from its raw file; nothing is planned or called")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    if args.from_file:
        answers = load(Path(args.from_file))
        print(format_report(answers, tuple(dict.fromkeys(a.fault for a in answers))))
        return

    faults = tuple(f for f in args.faults.split(",") if f)
    unknown = [f for f in faults if f not in FAULTS]
    if unknown:
        parser.error(f"unknown fault(s): {', '.join(unknown)}")
    cases, skipped = plan_cases(args.seeds, faults)
    calls, estimate = estimate_cost(cases)
    print(f"[aihf_eval.llm_eval] 모델 {MODEL} · 사례 {len(cases)}개 × {CALLS_PER_CASE}번 = 호출 {calls}회 · 예상 비용 ${estimate:.4f} (상한 ${args.max_cost:.2f}) | 가상 데이터만", flush=True)
    if estimate > args.max_cost:
        sys.exit(f"예상 비용이 상한을 넘는다: ${estimate:.4f} > ${args.max_cost:.2f}. 시드를 줄이거나 --max-cost를 올리고 다시 실행한다. 호출하지 않았다.")
    if args.dry_run:
        print("--dry-run: 호출하지 않았다.")
        return
    if client is None:
        client = ClaudeClient(load_api_key(Path(args.env_file)), max_cost_usd=args.max_cost)
    try:
        client.complete("Reply with the single word ok.", "ok")      # a one-call check of the key and the network before the real run
    except BudgetExceeded as e:
        sys.exit(f"--max-cost가 호출 한 번의 최대 비용보다 작다({e}). 호출하지 않았다.")
    answers = run(cases, client, workers=args.workers)
    print(format_report(answers, faults, client, (calls, estimate), skipped), flush=True)
    print(f"원자료: {save(answers).name} (aihf_eval/results/, git 제외)")


if __name__ == "__main__":
    main()
