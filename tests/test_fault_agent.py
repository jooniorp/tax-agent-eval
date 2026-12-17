from dataclasses import asdict

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from tax_agent.evaluation import fault_agent
from tax_agent.evaluation.classify_eval import YEAR, deductions
from tax_agent.evaluation.fault_eval import evaluate, faulty_export, topic_input
from tax_agent.simulation import simulate_user
from tax_agent.validate import topic_flags
from test_agent import ScriptedModel, call  # tests/ is on sys.path


def say(amount: int) -> str:
    return f"공제액은 {amount:,}원입니다." if amount else "공제액은 0원입니다."


def scripted(outcomes, answer):
    """One tool call, then `answer(outcome)`, for every case in turn: what a model that looks at the tool result does."""
    script = []
    for i, o in enumerate(outcomes):
        script += [call("compute_deduction", {"user_id": simulate_user(o.seed, YEAR).profile.user_id, "item": o.topic}, str(i)), AIMessage(answer(o))]
    return ScriptedModel(messages=iter(script))


@pytest.fixture(scope="module")
def reached():
    return fault_agent.to_ask(evaluate(users=12, faults=("missing", "duplicate", "unit", "refund_unapplied")))[:8]


def test_only_the_cases_that_reach_the_deduction_are_asked():
    outcomes = evaluate(users=12)
    asked = fault_agent.to_ask(outcomes)
    assert asked and len(asked) < len(outcomes)
    assert all(o.layer == "deduction" and o.faulty != o.truth for o in asked)
    assert not any(o.fault == "out_of_year" for o in asked)  # always absorbed by the year filter


def test_the_tool_hands_the_agent_the_faulty_value_not_the_true_one(reached):
    o = max(reached, key=lambda o: o.faulty)
    model = scripted([o], lambda o: say(o.faulty))
    fault_agent.run_cases(model, [o])
    tool_result = next(m for m in model.seen[-1] if isinstance(m, ToolMessage)).content
    assert f'"deduction": {o.faulty}' in tool_result and f'"deduction": {o.truth}' not in tool_result


def test_an_agent_that_says_what_its_tool_said_relays_every_fault(reached):
    cases = fault_agent.run_cases(scripted(reached, lambda o: say(o.faulty)), reached)
    assert len(cases) == len(reached)
    assert all(c.relayed and not c.right and not c.neither for c in cases)
    text = fault_agent.format_report(cases, "claude-haiku-5-5")
    n = len(reached)
    assert f"결함 때문에 틀린 답을 낸 질문(답 ≠ 참값): {n}/{n}" in text
    assert "툴 값도 참값도 아닌 답" not in text


def test_an_agent_that_answers_the_true_amount_anyway_is_right_despite_the_fault(reached):
    cases = fault_agent.run_cases(scripted(reached, lambda o: say(o.truth)), reached)
    assert all(c.right and not c.relayed for c in cases)
    assert f"결함 때문에 틀린 답을 낸 질문(답 ≠ 참값): 0/{len(reached)}" in fault_agent.format_report(cases, "claude-haiku-5-5")


def test_an_answer_that_is_neither_number_is_listed(reached):
    cases = fault_agent.run_cases(scripted(reached, lambda o: "잠시만요, 확인이 필요합니다."), reached)
    assert all(c.neither for c in cases)
    assert "툴 값도 참값도 아닌 답" in fault_agent.format_report(cases, "claude-haiku-5-5")


def test_a_warning_the_agent_never_got_still_counts_when_it_relays_the_fault():
    duplicates = fault_agent.to_ask(evaluate(users=12, faults=("duplicate",)))[:6]
    cases = fault_agent.run_cases(scripted(duplicates, lambda o: say(o.faulty)), duplicates)
    warned = [c for c in cases if c.outcome.noticed]
    assert warned and all(c.relayed for c in warned)  # the row check saw every one; the agent was never told
    assert f"{len(warned)}/{len(warned)}" in fault_agent.format_report(cases, "claude-haiku-5-5")


def test_the_control_agent_has_no_calculator_and_reads_the_faulty_sums_itself():
    o = next(o for o in fault_agent.to_ask(evaluate(users=12, faults=("duplicate",))) if o.topic == "card")
    user = simulate_user(o.seed, YEAR)
    clean, faulty = (asdict(topic_input(user, rows, "card")) for rows in (user.transactions, faulty_export(user, o.fault, o.topic)))
    field = next(k for k in clean if clean[k] != faulty[k])
    model = ScriptedModel(messages=iter([call("get_card_spending", {"user_id": user.profile.user_id, "year": YEAR}, "1"), AIMessage(say(12_345))]))
    [case] = fault_agent.run_cases(model, [o], variant="no_calculator")
    assert not {"compute_deduction", "calc_deduction"} & set(model.bound) and "get_card_spending" in model.bound
    assert f'"{field}": {faulty[field]}' in next(m for m in model.seen[-1] if isinstance(m, ToolMessage)).content
    assert case.neither  # it added a number of its own: neither the faulty tool value nor the truth
    assert "(no_calculator)" in fault_agent.format_report([case], "claude-haiku-5-5", "no_calculator")


def test_the_variant_changes_the_estimate_and_is_named_in_the_header(monkeypatch, capsys):
    outcomes = fault_agent.to_ask(evaluate(users=2))
    monkeypatch.setattr(fault_agent, "get_model", lambda name=None: ScriptedModel(messages=iter([])))
    estimates = {}
    for variant in ("combined", "no_calculator"):
        with pytest.raises(SystemExit):  # the guard stops each run before any call
            fault_agent.main(["--users", "2", "--variant", variant, "--max-estimated-cost", "0.0000001"])
        line = capsys.readouterr().out.splitlines()[0]
        assert f"variant={variant}" in line and f"{len(outcomes)} reach the deduction" in line
        estimates[variant] = line.split("~$")[1]
    assert estimates["no_calculator"] > estimates["combined"]  # more tokens per question: the rules are in the prompt


def clean_script(questions, answer):
    script = []
    for i, (seed, topic) in enumerate(questions):
        user = simulate_user(seed, YEAR)
        script += [call("compute_deduction", {"user_id": user.profile.user_id, "item": topic}, f"c{i}"), AIMessage(answer(deductions(user, user.transactions)[topic]))]
    return script


def test_main_prints_the_estimate_before_any_model_call(monkeypatch, capsys):
    outcomes = fault_agent.to_ask(evaluate(users=12))
    questions = fault_agent.false_alarm_questions(12)
    assert questions  # some clean exports are flagged, so the false-alarm path runs too
    model = ScriptedModel(messages=iter([*scripted(outcomes, lambda o: say(o.faulty)).messages, *clean_script(questions, say)]))
    monkeypatch.setattr(fault_agent, "get_model", lambda name=None: model)
    fault_agent.main(["--users", "12"])
    out = capsys.readouterr().out
    assert out.index("estimated cost") < out.index("그대로 전함") and f"질문 {len(outcomes)}개" in out
    assert f"plus {len(questions)} false-alarm questions" in out
    assert f"깨끗한 내보내기인데 오탐 경고가 붙은 질문 {len(questions)}개: 참값을 답함 {len(questions)}/{len(questions)} · 답이 데이터가 이상하다고 말함 0/{len(questions)}" in out


def test_the_cost_guard_stops_the_run_before_the_model_is_called(monkeypatch, capsys):
    model = ScriptedModel(messages=iter([]))  # any call would raise
    monkeypatch.setattr(fault_agent, "get_model", lambda name=None: model)
    with pytest.raises(SystemExit) as stop:
        fault_agent.main(["--users", "2", "--max-estimated-cost", "0.0000001"])
    assert stop.value.code == 2 and not model.seen and "refused" in capsys.readouterr().out


def test_a_case_is_flagged_when_a_check_has_something_to_say_about_the_rows_of_its_topic():
    duplicates = fault_agent.to_ask(evaluate(users=12, faults=("duplicate",)))[:5]
    cases = fault_agent.run_cases(scripted(duplicates, lambda o: say(o.faulty)), duplicates)
    assert all(c.flagged for c in cases)


def test_the_checked_agent_is_given_the_warnings_and_what_it_says_about_them_is_counted():
    duplicates = fault_agent.to_ask(evaluate(users=12, faults=("duplicate",)))[:4]
    doubting = lambda o: f"{say(o.faulty)} 다만 중복 결제로 보이는 거래가 있어 금액이 틀릴 수 있으니 확인해 주세요."  # noqa: E731
    model = scripted(duplicates, doubting)
    cases = fault_agent.run_cases(model, duplicates, variant="checked")
    assert all(c.mentions and c.relayed for c in cases)  # it keeps the tool's amount and says the data looks wrong
    tool_results = [m.content for seen in model.seen for m in seen if isinstance(m, ToolMessage)]
    assert tool_results and all('"data_warnings"' in text for text in tool_results)
    text = fault_agent.format_report(cases, "claude-haiku-5-5", "checked")
    assert "툴 결과(data_warnings)로 받았다" in text
    plain = scripted(duplicates, doubting)  # the same words, but the combined agent is not told anything
    fault_agent.run_cases(plain, duplicates)
    assert not any('"data_warnings"' in m.content for seen in plain.seen for m in seen if isinstance(m, ToolMessage))


def test_without_the_warning_a_keyword_hit_counts_as_the_readings_own_base_rate():
    missing = fault_agent.to_ask(evaluate(users=12, faults=("missing",)))[:4]
    cases = fault_agent.run_cases(scripted(missing, lambda o: say(o.faulty)), missing)
    text = fault_agent.format_report(cases, "claude-haiku-5-5", "combined")
    assert "이 변형의 에이전트는 경고를 받지 않는다" in text and "대조군" in text


def test_false_alarm_questions_are_the_clean_exports_a_check_flags_and_a_calm_answer_is_the_right_one():
    questions = fault_agent.false_alarm_questions(30)
    assert questions and all(topic_flags(simulate_user(seed, YEAR).transactions, YEAR, topic) for seed, topic in questions)
    assert all(0 <= seed < 30 for seed, _ in questions) and fault_agent.false_alarm_questions(30, topics=("rent",)) == []
    calm = fault_agent.run_false_alarm_cases(ScriptedModel(messages=iter(clean_script(questions, say))), questions)
    assert all(c.end_to_end and c.tool == c.truth for c in calm)
    alarmed = fault_agent.run_false_alarm_cases(ScriptedModel(messages=iter(clean_script(questions, lambda amount: say(amount) + " 중복 결제가 의심됩니다."))), questions)
    text = fault_agent.format_report([], "claude-haiku-5-5", "checked", alarmed)
    assert f"참값을 답함 {len(questions)}/{len(questions)} · 답이 데이터가 이상하다고 말함 {len(questions)}/{len(questions)}" in text
