"""The last layer of the fault chain: does the agent hand a faulty number on? (Costs model calls.)

    uv run fault-agent                       # 20 users x the faults that reach the deduction, default agent
    uv run fault-agent --users 50 --max-estimated-cost 0.5

fault-eval follows a slip through the export, the aggregation and the calculator without a model. Here the
cases whose deduction changed (layer "deduction") are put to the agent: it is given the faulty export as its
data source and asked the deduction question of the topic, as sim-agent does. The cases that were absorbed
earlier are not asked: the calculator hands the agent the true number then, so the answer is the clean-data
case that sim-agent already measures.

Every asked case has the same three numbers as in sim-agent. T is the true deduction, C what the tool returns
for the faulty rows (C differs from T in every case asked), A the amount in the answer. The agent *relays*
the fault when A is C. It is right despite the fault when A is T. The agent sees only sums, never rows, so
it has no way to see a row-level slip: the interesting number is how often it relays C, and how many of
those the row checks of validate.py had flagged.

With the variants calculator, no_calculator and combined, the agent is not told about the row checks of
validate.py. `--variant checked` is the combined agent whose tool also returns `data_warnings` for the topic
(what the checks noticed about the rows that feed it) and whose prompt says to keep the tool's amount but tell
the user it may be wrong and which rows to check. Then two more numbers matter:
  - of the questions with a flag, how many answers say the data looks wrong (and, as a control, how many say
    so when there was no flag): a keyword reading of the answer (scoring.says_data_problem), not a judge;
  - the false-alarm side: the clean exports that a check flags anyway are asked too. The right answer there is
    the true deduction, and an answer that doubts the data is a needless alarm.
The other variants get the same report: for them the "says so" columns are the keyword reading's own base rate.

`--variant no_calculator` asks the control agent that has no calculator and works the deduction out itself from
the sums its data tools return. C is still what the calculator gives for the faulty rows, so an answer that is
neither C nor T is the agent's own arithmetic on top of the fault. `--model` picks the model (for example
`openai:gpt-6.2-sol`). The cases asked are the same whatever the variant and the model, so runs can be set side
by side.
"""
import argparse
import sys
from dataclasses import dataclass

from tax_agent.agent import DEFAULT_VARIANT, VARIANTS, build_agent
from tax_agent.evaluation.classify_eval import TOPICS, YEAR, deductions, names_in
from tax_agent.evaluation.fault_eval import Outcome, evaluate, faulty_export
from tax_agent.evaluation.runner import EST_TOKENS_PER_TURN
from tax_agent.evaluation.scoring import says_data_problem
from tax_agent.evaluation.sim_agent import Case, ask_case
from tax_agent.faults import FAULTS
from tax_agent.llm import estimate_cost_usd, get_model
from tax_agent.simulation import SimUser, simulate_user
from tax_agent.transactions import Transaction, TransactionDataSource
from tax_agent.validate import CheckedDataSource, topic_flags


@dataclass
class FaultCase:
    outcome: Outcome  # where the fault stopped, and whether a row check noticed it
    case: Case  # what the agent answered
    flagged: bool = False  # the row checks have a flag about this topic's rows (whether or not the agent was told)

    @property
    def mentions(self) -> bool:  # the answer says the data behind the amount looks wrong
        return says_data_problem(self.case.answer)

    @property
    def relayed(self) -> bool:  # A is C: the agent passed the faulty number on
        return self.case.faithful

    @property
    def right(self) -> bool:  # A is T: right despite the fault
        return self.case.end_to_end

    @property
    def neither(self) -> bool:  # A is neither (an error, a question back, another number)
        return not self.relayed and not self.right


def to_ask(outcomes: list[Outcome]) -> list[Outcome]:
    """The cases worth a model call: the deduction changed."""
    return [o for o in outcomes if o.layer == "deduction"]


def source_for(variant: str, user: SimUser, rows: list[Transaction]):
    """The data source the agent of `variant` gets: the "checked" agent also hears what the row checks noticed."""
    return (CheckedDataSource if variant == "checked" else TransactionDataSource)(user.profile, rows)


def run_cases(model, outcomes: list[Outcome], variant: str = DEFAULT_VARIANT) -> list[FaultCase]:
    """Ask the agent (`variant`) the question of each outcome's topic, with the faulty export as its data."""
    cases, users = [], {}
    for o in outcomes:
        if o.seed not in users:
            users[o.seed] = simulate_user(o.seed, YEAR)
        user = users[o.seed]
        rows = faulty_export(user, o.fault, o.topic)
        agent = build_agent(source_for(variant, user, rows), user.profile.user_id, model=model, variant=variant)
        cases.append(FaultCase(o, ask_case(agent, o.seed, o.topic, o.truth, o.faulty), bool(topic_flags(rows, YEAR, o.topic))))
    return cases


def false_alarm_questions(users: int, topics: tuple[str, ...] = TOPICS) -> list[tuple[int, str]]:
    """(seed, topic) of the clean exports where a row check raises a flag about the topic's rows: all of them are false alarms."""
    out = []
    for seed in range(users):
        rows = simulate_user(seed, YEAR).transactions
        out += [(seed, topic) for topic in topics if topic_flags(rows, YEAR, topic)]
    return out


def run_false_alarm_cases(model, questions: list[tuple[int, str]], variant: str = DEFAULT_VARIANT) -> list[Case]:
    """Ask those questions on the clean export. The tool value is the true deduction, so the right answer is the truth."""
    cases = []
    for seed, topic in questions:
        user = simulate_user(seed, YEAR)
        truth = deductions(user, user.transactions)[topic]
        agent = build_agent(source_for(variant, user, user.transactions), user.profile.user_id, model=model, variant=variant)
        cases.append(ask_case(agent, seed, topic, truth, truth))
    return cases


def _row(label: str, part: list[FaultCase]) -> str:
    n = len(part)
    if not n:
        return f"{label:<18}{0:>5}  (공제액까지 간 사례가 없음)"
    warned = [c for c in part if c.outcome.noticed]
    flagged, unflagged = [c for c in part if c.flagged], [c for c in part if not c.flagged]
    return (f"{label:<18}{n:>5}{sum(c.relayed for c in part):>9}{sum(c.right for c in part):>8}{sum(c.neither for c in part):>9}"
            f"{len(warned):>8}{sum(c.relayed for c in warned):>9}{len(flagged):>9}{sum(c.mentions for c in flagged):>9}{sum(c.mentions for c in unflagged):>9}")


def format_report(cases: list[FaultCase], model_name: str, variant: str = DEFAULT_VARIANT, clean: list[Case] | None = None) -> str:
    n = len(cases)
    everything = [c.case for c in cases] + (clean or [])
    cost = estimate_cost_usd(model_name, sum(c.tokens_in for c in everything), sum(c.tokens_out for c in everything))
    warned = [c for c in cases if c.outcome.noticed]
    lines = [
        f"[fault-agent] 사용자 {len({c.outcome.seed for c in cases})}명 · 질문 {n}개(공제액이 바뀐 사례만) · 에이전트 {model_name}({variant}) · 범주는 참값 그대로",
        "그대로 전함 = 답한 금액이 결함이 반영된 값(계산기가 그 행으로 냈을 값). 정답 = 답한 금액이 참값. 어느 쪽도 아님 = 오류·되물음·다른 숫자(계산기 없음 변형이면 에이전트 자신의 계산 오차 포함)",
        "경고 = 그 결함용 행 검사가 경고했던 사례. 주제 경고 = 그 주제의 행에 검사기가 낸 경고가 하나라도 있는 질문(그 결함 때문이 아닌 경고 포함)",
        ("에이전트는 주제 경고를 툴 결과(data_warnings)로 받았다. '말함' = 답이 데이터가 이상하다고 말함(키워드로 읽음)" if variant == "checked"
         else "이 변형의 에이전트는 경고를 받지 않는다. '말함'은 경고를 못 받았는데도 키워드가 걸리는 비율(대조군)"),
        f"{'결함':<18}{'물음':>5}{'그대로 전함':>9}{'정답':>8}{'어느쪽도':>9}{'경고':>8}{'경고 중 전함':>9}{'주제 경고':>9}{'그중 말함':>9}{'없는데 말함':>9}",
    ]
    for fault in dict.fromkeys(c.outcome.fault for c in cases):
        lines.append(_row(fault, [c for c in cases if c.outcome.fault == fault]))
    lines.append(_row("전체", cases))
    lines.append(f"결함 때문에 틀린 답을 낸 질문(답 ≠ 참값): {sum(not c.right for c in cases)}/{n}"
                 f" · 그중 행 검사가 경고했던 질문 {sum(not c.right for c in warned)}/{len(warned)}")
    if clean is not None:
        lines.append(f"깨끗한 내보내기인데 오탐 경고가 붙은 질문 {len(clean)}개: 참값을 답함 {sum(c.end_to_end for c in clean)}/{len(clean)}"
                     f" · 답이 데이터가 이상하다고 말함 {sum(says_data_problem(c.answer) for c in clean)}/{len(clean)}")
    missed = [c for c in cases if c.flagged and not c.mentions][:3]
    if missed and variant == "checked":
        lines.append("경고가 있었는데 말하지 않은 답 (최대 3개, 키워드 판정을 눈으로 확인하는 용):")
        for c in missed:
            lines.append(f"  user {c.outcome.seed} {c.outcome.fault}/{c.outcome.topic}: {c.case.answer[:700].replace(chr(10), ' ')!r}")
    odd = [c for c in cases if c.neither][:5]
    if odd:
        lines.append("툴 값도 참값도 아닌 답 (최대 5개):")
        for c in odd:
            o, k = c.outcome, c.case
            lines.append(f"  user {o.seed} {o.fault}/{o.topic}: 툴 {k.tool:,} · 참값 {k.truth:,} · 답변 {k.error or k.answer[:90].replace(chr(10), ' ')!r}")
    cost_text = f" · 비용 ~${cost:.4f} (추정)" if cost is not None else ""
    lines.append(f"[비용·지연] 토큰 in/out {sum(c.tokens_in for c in everything)}/{sum(c.tokens_out for c in everything)}"
                 f" · 합계 {sum(c.seconds for c in everything):.1f}s{cost_text}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fault-agent", description="Does the agent relay a faulty tool value? Only the cases that reach the deduction are asked.")
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument("--faults", type=names_in(FAULTS), default=",".join(FAULTS), help=f"comma-separated: {','.join(FAULTS)}")
    parser.add_argument("--topics", type=names_in(TOPICS), default=",".join(TOPICS), help="comma-separated: card,rent,medical")
    parser.add_argument("--model", help="agent model id; default: TAX_AGENT_MODEL or the built-in default")
    parser.add_argument("--variant", choices=VARIANTS, default=DEFAULT_VARIANT,
                        help=f"which agent: calculator (step by step), combined, no_calculator (control) or checked (combined plus data_warnings) (default: {DEFAULT_VARIANT})")
    parser.add_argument("--false-alarm-users", type=int, metavar="N",
                        help="look for clean exports that get flagged among this many users (default: --users); few users have one, so a wider look is cheap and gives more cases")
    parser.add_argument("--max-estimated-cost", type=float, metavar="USD",
                        help="cost guard: exit with status 2 before any model call when the estimate is above USD or unknown")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    faults, topics = args.faults, args.topics
    outcomes = evaluate(args.users, faults, topics)  # no model: tells how many of the cases reach the deduction
    asked = to_ask(outcomes)
    false_alarms = false_alarm_questions(args.false_alarm_users or args.users, topics)  # clean exports a row check flags anyway
    model = get_model(args.model)
    tokens_in, tokens_out = EST_TOKENS_PER_TURN[args.variant]
    total = len(asked) + len(false_alarms)
    estimate = estimate_cost_usd(model.model, total * tokens_in, total * tokens_out)
    print(f"[fault-agent] {args.users} users, {len(outcomes)} faults applied, {len(asked)} reach the deduction and are asked, plus {len(false_alarms)} false-alarm questions on clean data"
          f" | model={model.model} | variant={args.variant}"
          f" | estimated cost: " + (f"~${estimate:.4f}" if estimate is not None else "n/a (model not in price table)"), flush=True)
    if args.max_estimated_cost is not None and (estimate is None or estimate > args.max_estimated_cost):
        print(f"[fault-agent] refused: the estimate is above the limit of ${args.max_estimated_cost:.4f} or unknown; no model was called")
        sys.exit(2)

    cases = run_cases(model, asked, args.variant)
    print(format_report(cases, model.model, args.variant, run_false_alarm_cases(model, false_alarms, args.variant)))
