import json
import random

from langchain_core.messages import AIMessage

from tax_agent.evaluation import judge
from tax_agent.evaluation.scoring import amounts
from test_agent import ScriptedModel  # tests/ is on sys.path

CARD = {"id": "card-x", "turns": ["카드 소득공제 얼마야?"], "expected": {"amount": 375_000}}
REFUSAL = {"id": "edge-x", "turns": ["교육비 공제는?"], "expected": {"unsupported": True}}
ZERO = {"id": "med-x", "turns": ["의료비 공제가 왜 0원이야?"], "expected": {"amount": 0}}
CARD_ANSWER = "카드 소득공제는 375,000원입니다. 총급여 3%인 150만 원을 넘는 부분만 공제됩니다."
REFUSAL_ANSWER = "교육비 세액공제는 이 서비스에서 지원하지 않습니다."


def scripted(*replies):
    usage = {"input_tokens": 50, "output_tokens": 5, "total_tokens": 55}
    return ScriptedModel(messages=iter([AIMessage(r, usage_metadata=usage) for r in replies]))


def test_kinds_and_the_description_of_the_correct_outcome():
    assert [judge.kind_of(e) for e in ({"amount": 5}, {"amount": 0}, {"amounts": [1, 2]}, {"eligible": False}, {"unsupported": True}, {"not_found": True})] \
        == ["amount", "zero", "amounts", "ineligible", "unsupported", "not_found"]
    assert "exactly 375,000 won" in judge.describe({"amount": 375_000})
    assert "1,000 won, 2,000 won" in judge.describe({"amounts": [1_000, 2_000]})


def test_the_judge_reads_the_json_verdict_whatever_surrounds_it_and_marks_a_broken_reply_as_no_verdict():
    ask = lambda reply: judge.Judge(scripted(reply))(CARD["turns"], CARD["expected"], CARD_ANSWER)  # noqa: E731
    ok = ask('Sure. {"correct": true, "reason": "states 375,000"} done')
    assert ok.ok is True and ok.reason == "states 375,000" and (ok.tokens_in, ok.tokens_out) == (50, 5)
    assert ask('```json\n{"correct": false, "reason": "other amount"}\n```').ok is False
    assert ask('{"correct": true, "reason": "r"}\nNote: {x} is unclear.').ok is True  # braces after the verdict
    assert ask('For {the answer}: {"correct": false, "reason": "r"}').ok is False  # and before it
    assert ask('{"correct": true}\nOn second thought: {"correct": false}').ok is None  # two verdicts: no guess
    for broken in ("I cannot say", "{}", '{"correct": "yes"}', "{not json}"):
        assert ask(broken).ok is None, broken


def test_the_prompt_carries_the_questions_the_correct_outcome_and_the_answer():
    model = scripted('{"correct": true, "reason": "x"}')
    judge.Judge(model)(["첫 질문", "둘째 질문"], {"amount": 1_234}, "답변 본문")
    prompt = model.seen[0][1].content
    assert "1. 첫 질문" in prompt and "2. 둘째 질문" in prompt and "exactly 1,234 won" in prompt and "답변 본문" in prompt


def test_other_notations_of_the_same_amount_and_small_mistakes_are_built_from_a_real_answer():
    assert judge.notations(375_000) == {"spaced": "375,000 원", "man_style": "37만 5천 원", "decimal_man": "37.5만 원"}
    assert judge.notations(5_300_000)["man_style"] == "530만 원" and "decimal_man" not in judge.notations(5_300_000)
    assert judge.notations(1_581_549)["man_style"] == "158만 1,549원"
    assert judge.mistakes(1_581_549)["near_15"] == 1_581_564
    assert judge.swapped_digits(5_300_000) == 3_500_000 and judge.swapped_digits(1_111) is None
    for name, text in judge.notations(375_000).items():
        read = amounts(judge.replace_amount(CARD_ANSWER, 375_000, text))
        if name == "decimal_man":
            assert 375_000 not in read  # the regex cannot read "37.5만 원": the case a judge is wanted for
        else:
            assert 375_000 in read  # the other notations are read back as the same amount
    changed = judge.replace_amount(CARD_ANSWER, 375_000, "390,000원")
    assert "390,000원입니다" in changed and "375" not in changed and "150만 원" in changed  # only the stated amount moved
    assert judge.replace_amount("공제는 없습니다.", 375_000, "1원") is None


def test_the_synthetic_cases_have_the_label_the_construction_gives():
    positives = [{"item": CARD, "answer": CARD_ANSWER}, {"item": REFUSAL, "answer": REFUSAL_ANSWER},
                 {"item": ZERO, "answer": "공제액은 0원입니다."},
                 {"item": {**CARD, "id": "card-y", "expected": {"amount": 420_000}}, "answer": "카드 소득공제는 420,000원입니다."}]
    cases = judge.build_synthetic(positives, per_type=5, rng=random.Random(1))
    sources = {c.source for c in cases}
    assert {"spaced", "man_style", "decimal_man", "near_15", "tenfold", "digit_swap", "cross_refusal_to_amount", "cross_amount_to_refusal", "cross_other_amount"} <= sources
    assert all(c.label is True for c in cases if c.source in ("spaced", "man_style", "decimal_man"))
    assert all(c.label is False for c in cases if c.source.startswith(("near", "tenfold", "digit", "cross")))
    # a refusal is never given another refusal-like answer: that pair could be right (zero vs not eligible)
    assert not any(c.item_id in ("edge-x", "med-x") and c.answer in ("공제액은 0원입니다.", REFUSAL_ANSWER) for c in cases if c.source.startswith("cross"))


def test_a_report_gives_each_method_its_hits_on_known_labels_and_lists_the_disagreements_on_real_answers():
    right = judge.Case("A", "decimal_man", "card-x", "amount", CARD["turns"], CARD["expected"], "공제는 37.5만 원입니다.", True)
    wrong = judge.Case("A", "near_15", "card-x", "amount", CARD["turns"], CARD["expected"], "공제는 375,015원입니다.", False)
    real = judge.Case("B", "real", "edge-x", "unsupported", REFUSAL["turns"], REFUSAL["expected"], "그건 조회할 수가 없네요.", None)
    verdicts = iter(['{"correct": true, "reason": "37.5만 = 375,000"}', '{"correct": false, "reason": "15 won off"}', '{"correct": true, "reason": "a refusal"}'])
    judge.run_cases(judge.Judge(scripted(*verdicts)), [right, wrong, real], workers=1)
    assert right.regex is False and wrong.regex is False  # the regex cannot read a decimal, and it does reject the wrong amount
    text = judge.format_report([right, wrong, real], "scripted", (150, 15))
    assert "decimal_man" in text and "near_15" in text
    assert "정규식: 맞는 답을 받아들임 0/1 · 틀린 답을 거부함 1/1" in text and "판정 모델: 맞는 답을 받아들임 1/1 · 틀린 답을 거부함 1/1" in text
    assert "같은 판정 0/1" in text and "불일치 edge-x (unsupported)" in text


def test_main_prints_the_estimate_first_refuses_above_the_limit_and_saves_the_verdicts(monkeypatch, tmp_path, capsys):
    import pytest

    results = tmp_path / "results"
    results.mkdir()
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text("\n".join(json.dumps(i) for i in (
        {**CARD, "checks": []}, {**REFUSAL, "checks": []})), encoding="utf-8")
    record = {"model": "claude-haiku-5-5", "variant": "combined", "results": [
        {"id": "card-x", "answer": CARD_ANSWER, "turn_answers": [CARD_ANSWER], "passed": True, "answer_ok": True, "rules_ok": True, "topic": "card", "tokens_in": 1, "tokens_out": 1, "seconds": 1.0, "checks": []},
        {"id": "edge-x", "answer": REFUSAL_ANSWER, "turn_answers": [REFUSAL_ANSWER], "passed": True, "answer_ok": True, "rules_ok": True, "topic": "edge", "tokens_in": 1, "tokens_out": 1, "seconds": 1.0, "checks": []}]}
    (results / "20261119-000000.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    args = ["--dir", str(results), "--dataset", str(dataset), "--real", "2", "--per-type", "2"]

    model = scripted(*['{"correct": true, "reason": "ok"}'] * 40)
    monkeypatch.setattr(judge, "get_model", lambda name=None: model)
    with pytest.raises(SystemExit) as stop:
        judge.main([*args, "--judge-model", "openai:gpt-6.2-sol", "--max-estimated-cost", "0.0000001"])
    assert stop.value.code == 2 and model.seen == []  # refused before any call

    judge.main(args)
    out = capsys.readouterr().out
    assert out.index("estimated cost") < out.index("A. 정답이 정해진 합성 사례") and "B. 실제 답변" in out
    assert list((tmp_path / "evals" / "results" / "judge").glob("*.json"))
