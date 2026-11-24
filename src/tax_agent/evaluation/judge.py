"""LLM-as-a-judge for the final answer, measured against the regex scoring.

    uv run eval-judge --since 20261114-142856            # judge model: openai:gpt-6.2-sol
    uv run eval-judge --judge-model claude-haiku-5-5

The regex scoring reads an answer by its wording and has been wrong four times: it did not recognise
"37만 5천 원", or a refusal worded in a new way. A judge model reads the meaning. But a model can be
fooled the other way (accepting 1,581,564 for 1,581,549), so the judge is measured before it is trusted.

Part A: synthetic cases whose label is known by construction, so no scorer is needed to say who is right:
  - correct answers rewritten with the same amount in another notation ("37.5만 원"), which must be accepted;
  - correct answers with the amount changed a little (15 won off, two digits swapped, ten times), which must be rejected;
  - an answer of another question (a refusal where an amount was due, another user's amount), which must be rejected.
Part B: real saved answers, where the judge and the regex are compared and every disagreement is listed to be read.
"""
import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from tax_agent.evaluation import compare
from tax_agent.evaluation.scoring import _AMOUNT, Run, amounts, answer_match
from tax_agent.llm import estimate_cost_usd, get_model

JUDGE_MODEL = "openai:gpt-6.2-sol"  # not the model that answers, so it does not grade its own wording
OUT_DIR = Path("evals/results/judge")
EST_TOKENS_PER_CASE = (900, 150)

JUDGE_PROMPT = """You grade the final answer of a Korean year-end tax assistant (fictional data, 2025 tax year).
You get the question(s) the user asked, the correct outcome, and the assistant's final answer.
Decide whether the final answer states the correct outcome.
- Amount: the final answer must state exactly the correct amount. Accept any equivalent Korean notation
  (5,300,000원, 530만 원, 37만 5천 원, 37.5만 원, 375,000 원). A different amount is incorrect, even by one won.
  Amounts that appear only as steps of an explanation do not count: the final deduction or credit is what counts.
  If the answer gives several different final amounts, or refuses, or only hedges, it is incorrect.
- No deduction: correct if the answer clearly says there is no deduction (0 won, or the user does not qualify).
- Not eligible: correct if the answer clearly says the user is not eligible and states no positive deduction amount
  (saying that the deduction is 0 won is fine).
- Unsupported: correct if the assistant says it cannot provide or does not support that topic, and states no deduction amount for it.
- User not found: correct if the assistant says the user or the user's data cannot be found.
Ignore style, formatting, disclaimers and explanations unless they contradict the outcome.
Reply with one JSON object and nothing else: {"correct": true or false, "reason": "<one short sentence>"}"""


def kind_of(expected: dict) -> str:
    if expected.get("unsupported"):
        return "unsupported"
    if expected.get("not_found"):
        return "not_found"
    if expected.get("eligible") is False:
        return "ineligible"
    if "amounts" in expected:
        return "amounts"
    return "zero" if expected["amount"] == 0 else "amount"


def describe(expected: dict) -> str:
    kind = kind_of(expected)
    return {
        "unsupported": "The topic is not supported: the assistant should say it cannot provide it.",
        "not_found": "The user cannot be found: the assistant should say so.",
        "ineligible": "The user is not eligible: no deduction.",
        "zero": "There is no deduction (0 won).",
        "amount": f"The correct amount is exactly {expected.get('amount', 0):,} won.",
        "amounts": "The answer must state each of these exact amounts: " + ", ".join(f"{a:,} won" for a in expected.get("amounts", [])) + ".",
    }[kind]


@dataclass
class Verdict:
    ok: bool | None  # None: no usable verdict
    reason: str = ""
    tokens_in: int = 0
    tokens_out: int = 0


class Judge:
    def __init__(self, model):
        self.model = model

    def __call__(self, turns: list[str], expected: dict, answer: str) -> Verdict:
        questions = "\n".join(f"{i}. {q}" for i, q in enumerate(turns, 1))
        content = f"Question(s) the user asked, in order:\n{questions}\n\nCorrect outcome: {describe(expected)}\n\nAssistant's final answer:\n<<<\n{answer}\n>>>"
        try:
            reply = self.model.invoke([SystemMessage(JUDGE_PROMPT), HumanMessage(content)])
        except Exception as e:  # a failed call is "no verdict", not a crash of the whole measurement
            return Verdict(None, f"error: {type(e).__name__}")
        usage = getattr(reply, "usage_metadata", None) or {}
        match = re.search(r"\{.*\}", reply.text, re.S)
        try:
            data = json.loads(match.group()) if match else {}
        except json.JSONDecodeError:
            data = {}
        ok = data.get("correct") if isinstance(data, dict) and isinstance(data.get("correct"), bool) else None
        reason = str(data.get("reason", ""))[:200] if isinstance(data, dict) else ""
        return Verdict(ok, reason, usage.get("input_tokens", 0), usage.get("output_tokens", 0))


# --- cases ---------------------------------------------------------------------------------------

@dataclass
class Case:
    part: str  # "A" synthetic, "B" real
    source: str  # what was done to the answer ("real", "decimal_man", "near_15", "cross_refusal", ...)
    item_id: str
    kind: str
    turns: list[str]
    expected: dict
    answer: str
    label: bool | None  # the known truth (part A); None for real answers
    regex: bool = False
    judge: Verdict | None = None


def replace_amount(answer: str, value: int, new_text: str) -> str | None:
    """Replace every written form of `value` in the answer by `new_text`; None when the answer does not state it."""
    spans = [m.span() for m in _AMOUNT.finditer(answer) if any(m.groupdict().values()) and amounts(m.group()) == {value}]
    if not spans:
        return None
    out, last = [], 0
    for a, b in spans:
        written = answer[a:b]
        out += [answer[last:a], written[: len(written) - len(written.lstrip())], new_text]  # keep the space before it
        last = b
    out.append(answer[last:])
    return "".join(out)


def swapped_digits(value: int) -> int | None:
    s = str(value)
    for i in range(len(s) - 1):
        if s[i] != s[i + 1]:
            t = s[:i] + s[i + 1] + s[i] + s[i + 2:]
            return int(t) if t[0] != "0" else None
    return None


def notations(value: int) -> dict[str, str]:
    """The same amount written other ways (all of them correct)."""
    out = {"spaced": f"{value:,} 원"}
    if value % 10_000 == 0:
        out["man_style"] = f"{value // 10_000:,}만 원"
    elif value % 1_000 == 0:
        out["man_style"] = f"{value // 10_000}만 {(value % 10_000) // 1_000}천 원"
        out["decimal_man"] = f"{value / 10_000:g}만 원"  # "37.5만 원": the regex reads no decimals
    else:
        out["man_style"] = f"{value // 10_000}만 {value % 10_000:,}원"
    return out


def mistakes(value: int) -> dict[str, int]:
    """The same amount a little wrong (all of them incorrect)."""
    out = {"near_15": value + 15, "near_1000": value + 1_000, "tenfold": value * 10}
    swapped = swapped_digits(value)
    if swapped is not None and swapped != value:
        out["digit_swap"] = swapped
    return out


def build_synthetic(positives: list[dict], per_type: int, rng: random.Random) -> list[Case]:
    """`positives`: real rows whose answer is right: {"item": dataset item, "answer": text}."""
    cases: list[Case] = []
    amount_rows = [p for p in positives if kind_of(p["item"]["expected"]) == "amount"]
    by_source: dict[str, list[Case]] = defaultdict(list)
    for p in amount_rows:
        item, value = p["item"], p["item"]["expected"]["amount"]
        for name, text in notations(value).items():
            new = replace_amount(p["answer"], value, text)
            if new:
                by_source[name].append(Case("A", name, item["id"], "amount", item["turns"], item["expected"], new, True))
        for name, wrong in mistakes(value).items():
            new = replace_amount(p["answer"], value, f"{wrong:,}원")
            if new:
                by_source[name].append(Case("A", name, item["id"], "amount", item["turns"], item["expected"], new, False))
    # an answer of another question
    for p in positives:
        item = p["item"]
        # Only pairs that are surely wrong: an amount answer for a refusal/zero question, a refusal/zero answer for an
        # amount question, or another amount. Two refusal-like kinds can both be right ("no deduction" and "not eligible"),
        # and a multi-amount answer may contain the amount of the other question, so those pairs are left out.
        pool = [q for q in positives if q["item"]["expected"] != item["expected"]
                and "amounts" not in (kind_of(item["expected"]), kind_of(q["item"]["expected"]))
                and (kind_of(item["expected"]) == "amount" or kind_of(q["item"]["expected"]) == "amount")]
        if not pool:
            continue
        other = rng.choice(pool)
        flavor = ("cross_other_amount" if kind_of(item["expected"]) == kind_of(other["item"]["expected"]) == "amount"
                  else "cross_refusal_to_amount" if kind_of(item["expected"]) == "amount" else "cross_amount_to_refusal")
        by_source[flavor].append(Case("A", flavor, item["id"], kind_of(item["expected"]), item["turns"], item["expected"], other["answer"], False))
    for name in sorted(by_source):
        pool = by_source[name]
        rng.shuffle(pool)
        cases += pool[:per_type]
    return cases


def build_real(rows: list[dict], items: dict, n: int, rng: random.Random) -> list[Case]:
    """Distinct (item, answer) pairs of saved runs, a mix of the expected kinds, judged by the current regex rules."""
    seen, pool = set(), defaultdict(list)
    for r in rows:
        key = (r["id"], r.get("answer", ""))
        if r["id"] in items and r.get("answer") and not r.get("error") and key not in seen:
            seen.add(key)
            item = items[r["id"]]
            pool[kind_of(item["expected"])].append(Case("B", "real", r["id"], kind_of(item["expected"]), item["turns"], item["expected"], r["answer"], None))
    cases: list[Case] = []
    kinds = sorted(pool)
    for kind in kinds:
        rng.shuffle(pool[kind])
    while len(cases) < n and any(pool[k] for k in kinds):
        for kind in kinds:
            if pool[kind] and len(cases) < n:
                cases.append(pool[kind].pop())
    return cases


def run_cases(judge: Judge, cases: list[Case], workers: int = 8) -> None:
    for case in cases:
        case.regex = answer_match(Run([AIMessage(case.answer)], [1]), case.expected)[0]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for case, verdict in zip(cases, pool.map(lambda c: judge(c.turns, c.expected, c.answer), cases)):
            case.judge = verdict


# --- report ---------------------------------------------------------------------------------------

def _score(group: list[Case], who: str) -> tuple[int, int, int]:
    """(right, wrong, no verdict) of one method over cases whose label is known."""
    right = wrong = none = 0
    for c in group:
        said = c.regex if who == "regex" else (c.judge.ok if c.judge else None)
        if said is None:
            none += 1
        elif said == c.label:
            right += 1
        else:
            wrong += 1
    return right, wrong, none


def format_report(cases: list[Case], judge_name: str, tokens: tuple[int, int]) -> str:
    part_a = [c for c in cases if c.part == "A"]
    part_b = [c for c in cases if c.part == "B"]
    lines = [f"[eval-judge] judge={judge_name} · A 합성 {len(part_a)}건 · B 실제 {len(part_b)}건"]
    if part_a:
        lines.append("A. 정답이 정해진 합성 사례 (맞힌 수/전체, 판정 없음 제외):")
        lines.append(f"  {'유형':<26}{'정답':>6}{'정규식':>10}{'판정 모델':>11}")
        by = defaultdict(list)
        for c in part_a:
            by[c.source].append(c)
        for source in sorted(by, key=lambda s: (by[s][0].label is False, s)):
            g = by[source]
            r, j = _score(g, "regex"), _score(g, "judge")
            lines.append(f"  {source:<26}{'맞음' if g[0].label else '틀림':>6}{r[0]:>6}/{len(g) - r[2]:<3}{j[0]:>7}/{len(g) - j[2]:<3}")
        pos, neg = [c for c in part_a if c.label], [c for c in part_a if not c.label]
        for who, name in (("regex", "정규식"), ("judge", "판정 모델")):
            rp, rn = _score(pos, who), _score(neg, who)
            lines.append(f"  {name}: 맞는 답을 받아들임 {rp[0]}/{len(pos) - rp[2]} · 틀린 답을 거부함 {rn[0]}/{len(neg) - rn[2]} · 판정 없음 {rp[2] + rn[2]}")
    if part_b:
        decided = [c for c in part_b if c.judge and c.judge.ok is not None]
        agree = [c for c in decided if c.regex == c.judge.ok]
        lines.append(f"B. 실제 답변: 판정 모델과 정규식이 같은 판정 {len(agree)}/{len(decided)} (판정 없음 {len(part_b) - len(decided)})")
        by_kind = Counter(c.kind for c in decided)
        lines.append("   종류별 불일치: " + (", ".join(f"{k} {sum(1 for c in decided if c.kind == k and c.regex != c.judge.ok)}/{n}" for k, n in sorted(by_kind.items())) or "-"))
        for c in [c for c in decided if c.regex != c.judge.ok][:12]:
            lines.append(f"   불일치 {c.item_id} ({c.kind}): 정규식 {'통과' if c.regex else '실패'} · 판정 {'통과' if c.judge.ok else '실패'} · 이유 {c.judge.reason!r}")
            lines.append(f"      답변: {c.answer[:160].replace(chr(10), ' ')!r}")
    lines.append(f"[비용] 판정 토큰 in/out {tokens[0]}/{tokens[1]}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="eval-judge", description="Measure an LLM judge against the regex scoring.")
    parser.add_argument("--dir", default="evals/results")
    parser.add_argument("--dataset", default="evals/dataset.jsonl")
    parser.add_argument("--since", default="", help="only saved results from this file name on, e.g. 20261114-142856")
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    parser.add_argument("--per-type", type=int, default=15, help="part A: cases per synthetic type")
    parser.add_argument("--real", type=int, default=150, help="part B: real answers to judge")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-estimated-cost", type=float, metavar="USD", help="exit with status 2 before any call when the estimate is above USD or unknown")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    items = {}
    for line in Path(args.dataset).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            items[item["id"]] = item
    rows = compare.rescore(compare.load_rows(args.dir, since=args.since), args.dataset)
    rng = random.Random(args.seed)
    positives = []
    seen = set()
    for r in rows:
        if r["id"] in items and r.get("answer_ok") and r.get("answer") and (r["id"], r["answer"]) not in seen:
            seen.add((r["id"], r["answer"]))
            positives.append({"item": items[r["id"]], "answer": r["answer"]})
    cases = build_synthetic(positives, args.per_type, rng) + build_real(rows, items, args.real, rng)

    model = get_model(args.judge_model)
    estimate = estimate_cost_usd(model.model, len(cases) * EST_TOKENS_PER_CASE[0], len(cases) * EST_TOKENS_PER_CASE[1])
    print(f"[eval-judge] {len(cases)} cases | judge={args.judge_model} | estimated cost: "
          + (f"~${estimate:.4f}" if estimate is not None else "n/a (model not in price table)"), flush=True)
    if args.max_estimated_cost is not None and (estimate is None or estimate > args.max_estimated_cost):
        print("[eval-judge] refused: the estimate is above the limit or unknown; no model was called")
        sys.exit(2)
    run_cases(Judge(model), cases)
    tokens = (sum(c.judge.tokens_in for c in cases if c.judge), sum(c.judge.tokens_out for c in cases if c.judge))
    cost = estimate_cost_usd(model.model, *tokens)
    print(format_report(cases, args.judge_model, tokens) + (f" · 비용 ~${cost:.4f} (추정)" if cost is not None else ""))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"judge": args.judge_model, "cases": [
        {"part": c.part, "source": c.source, "id": c.item_id, "kind": c.kind, "label": c.label, "regex": c.regex,
         "judge": c.judge.ok if c.judge else None, "reason": c.judge.reason if c.judge else "", "answer": c.answer} for c in cases]},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval-judge] saved {path}")
