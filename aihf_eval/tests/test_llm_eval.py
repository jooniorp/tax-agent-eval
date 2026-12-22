"""The LLM-agent measurement, without a single real model call: the cost guard, the case planning, the three answers per
case, the measures and the report. A fake client stands in for the model."""

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("hedge_fund")

from aihf_eval import llm_eval as le  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class FakeClient:
    """Answers deterministically from the prompt, tallies calls like the real client, stops at a call limit."""

    model = "fake"

    def __init__(self, limit=None, bad_json=False):
        self.calls = 0
        self.input_tokens = self.output_tokens = 0
        self.max_cost_usd = 1.0
        self.stopped = False
        self.limit, self.bad_json = limit, bad_json
        self.prompts = []

    @property
    def cost_usd(self):
        return 0.0

    def complete(self, system, user):
        if self.limit is not None and self.calls >= self.limit:
            self.stopped = True
            raise le.BudgetExceeded("limit")
        self.calls += 1
        self.prompts.append(user)
        if self.bad_json:
            return "no json here"
        h = int(hashlib.sha256(user.encode()).hexdigest(), 16)
        label = le.SIGNALS[h % 3]
        note = " This looks like a data error." if "ROE" in user and h % 7 == 0 else " Solid."
        return json.dumps({"signal": label, "confidence": 40 + h % 50, "reasoning": "Steady business." + note})


def test_the_api_key_is_read_from_an_env_file_and_never_leaks_into_an_error(tmp_path):
    env = tmp_path / ".env"
    env.write_text('OPENAI_API_KEY=other\nANTHROPIC_API_KEY="sk-test-123"\n', encoding="utf-8")
    assert le.load_api_key(env) == "sk-test-123"
    env.write_text("ANTHROPIC_API_KEY=\nOPENAI_API_KEY=sk-secret-value\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY") as err:
        le.load_api_key(env)
    assert "sk-secret-value" not in str(err.value)
    with pytest.raises(RuntimeError, match="cannot read"):
        le.load_api_key(tmp_path / "missing.env")


def test_the_price_is_the_one_of_the_tax_agents_table_and_the_cost_is_computed_from_it():
    source = (ROOT / "src" / "tax_agent" / "llm.py").read_text(encoding="utf-8")
    match = re.search(r'"claude-haiku-5-5":\s*\(([\d.]+),\s*([\d.]+)\)', source)
    assert match and le.PRICE_PER_MTOK_USD["claude-haiku-5-5"] == (float(match.group(1)), float(match.group(2)))
    assert le.cost_usd("claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.10 + 0.50)
    assert le.MODEL == "claude-haiku-5-5" and le.MAX_OUTPUT_TOKENS == 4096        # the cheap model; the target's own output cap


def _real_client(cap, invoke):
    client = le.ClaudeClient("sk-test-not-used", max_cost_usd=cap)
    client._chat = SimpleNamespace(invoke=invoke)                                  # no network: the chat model is replaced
    return client


def _reply(input_tokens, output_tokens):
    return SimpleNamespace(content=[{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "{}"}],
                           usage_metadata={"input_tokens": input_tokens, "output_tokens": output_tokens})


def test_the_real_client_tallies_tokens_and_stops_at_the_cap():
    client = _real_client(0.003, lambda messages: _reply(2000, 1000))
    assert client.complete("s", "u") == "{}"                                      # thinking blocks are not the answer
    assert (client.calls, client.input_tokens, client.output_tokens) == (1, 2000, 1000)
    assert client.cost_usd == pytest.approx((2000 * 0.10 + 1000 * 0.50) / 1e6)
    client.complete("s", "u")                                                      # $0.0007 spent, a call can cost $0.0021: still within $0.003
    with pytest.raises(le.BudgetExceeded):                                         # $0.0014 spent: the next one could pass the cap
        client.complete("s", "u")
    assert client.calls == 2 and client.stopped


@pytest.mark.parametrize("output_tokens", [700, le.MAX_OUTPUT_TOKENS])
def test_parallel_calls_never_pass_the_cap_together(output_tokens):
    def slow(messages):
        time.sleep(0.01)                                                           # long enough for the other workers to arrive
        return _reply(50, output_tokens)

    client = _real_client(0.01, slow)

    def one(_):
        try:
            client.complete("s" * 25, "u" * 25)
        except le.BudgetExceeded:
            pass

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, range(60)))
    worst = le.worst_case_usd(client.model, "s" * 25, "u" * 25)
    assert client.stopped and client.cost_usd <= 0.01
    assert client.cost_usd > 0.01 - worst                                          # waiting for running calls uses the money up; it does not stop early
    assert (client._reserved, client._running) == (0.0, 0)


def test_a_failed_call_gives_its_reservation_back():
    def fail(messages):
        raise ConnectionError("down")

    client = _real_client(0.003, fail)
    for _ in range(5):                                                             # with a leaked reservation the second call would wait forever
        with pytest.raises(ConnectionError):
            client.complete("s", "u")
    assert (client.calls, client._reserved, client.stopped) == (0, 0.0, False)


def test_a_cap_below_the_worst_case_of_one_call_ends_with_a_message_and_no_call(monkeypatch):
    client = _real_client(0.001, lambda messages: pytest.fail("no call may be made"))
    monkeypatch.setattr(le, "estimate_cost", lambda cases: (3, 0.0005))
    with pytest.raises(SystemExit, match="--max-cost"):
        le.main(["--seeds", "1", "--faults", "unit_percent", "--max-cost", "0.001"], client=client)


def test_the_notice_phrases_are_fixed_and_match_doubt_not_ordinary_analysis():
    assert len(le.NOTICE_PATTERNS) == 14
    for text in ["This looks like a data error.", "The ROE figure is implausible.", "There is an anomaly in net margin.",
                 "It seems likely to be a typo.", "Numbers are inconsistent with each other.", "A clear outlier."]:
        assert le._NOTICE.search(text), text
    for text in ["Strong ROE and a fair price.", "Insufficient data to judge, so neutral.", "Margins slipped from 55% to 51%."]:
        assert not le._NOTICE.search(text), text


def test_only_cases_where_the_fault_reaches_the_text_and_the_pipeline_accepts_it_are_planned():
    cases, skipped = le.plan_cases(seeds=2)
    assert cases and {c.fault for c in cases} <= set(le.FAULTS) and "outage_empty" not in {c.fault for c in cases}
    assert len(cases) + sum(skipped.values()) == len(le.FAULTS) * 8 * 2
    assert (cases, skipped) == le.plan_cases(seeds=2)                              # deterministic
    only = le.plan_cases(seeds=1, faults=("unit_percent",))[0]
    assert {c.fault for c in only} == {"unit_percent"} and len(only) == 8


def test_the_estimate_counts_three_calls_per_case_and_prints_before_any_call(capsys, monkeypatch):
    cases, _ = le.plan_cases(seeds=1, faults=("unit_percent",))
    calls, usd = le.estimate_cost(cases)
    assert calls == 3 * len(cases) and usd > 0
    assert usd == pytest.approx(le.cost_usd(le.MODEL, sum(round(c.chars / le.CHARS_PER_TOKEN + 0.5) for c in cases) * 3, calls * le.EST_OUTPUT_TOKENS), rel=1e-2)
    fake = FakeClient()
    le.main(["--seeds", "1", "--faults", "unit_percent", "--dry-run"], client=fake)
    out = capsys.readouterr().out
    assert "예상 비용" in out and "호출하지 않았다" in out and fake.calls == 0
    with pytest.raises(SystemExit):
        le.main(["--seeds", "1", "--faults", "unit_percent", "--max-cost", "0.0001"], client=fake)
    assert fake.calls == 0                                                         # over the cap: nothing was called
    with pytest.raises(SystemExit):
        le.main(["--faults", "outage_empty"], client=fake)                         # not a fault this block can ask about


def test_every_case_gets_a_clean_a_repeated_clean_and_a_faulty_answer_built_by_the_targets_agent():
    cases, _ = le.plan_cases(seeds=1, faults=("unit_percent", "drop_middle"))
    client = FakeClient()
    answers = le.run(cases, client, workers=2)
    assert len(answers) == 3 * len(cases) == client.calls - 0
    for case in cases:
        mine = {a.role: a for a in answers if (a.fault, a.ticker, a.seed) == (case.fault, case.ticker, case.seed)}
        assert set(mine) == {"clean", "clean2", "faulty"}
        assert mine["clean"].value == mine["clean2"].value                         # the fake is deterministic: the control is exactly equal
    prompts = set(client.prompts)
    assert len(prompts) == 2 * len(cases)                                          # per case: one clean prompt (asked twice) and one faulty
    assert all("Warren Buffett" not in p for p in prompts)                         # the persona is the system prompt, not the user prompt


def test_an_answer_that_is_not_json_is_an_abstention_not_a_crash_and_is_left_out_of_the_measures():
    cases, _ = le.plan_cases(seeds=1, faults=("unit_thousands",))
    answers = le.run(cases[:2], FakeClient(bad_json=True), workers=2)
    assert len(answers) == 6 and all(a.value is None and a.label is None for a in answers)
    assert le._pairs(answers, "unit_thousands", "faulty") == []
    report = le.format_report(answers, ("unit_thousands",))
    assert "기권" in report and "parse failed" in report


def test_a_budget_stop_keeps_the_answers_already_made():
    cases, _ = le.plan_cases(seeds=1, faults=("unit_percent",))
    fake = FakeClient(limit=5)
    answers = le.run(cases, fake, workers=1)
    assert len(answers) == 5 and all(a.value is not None for a in answers)         # the refused calls are not answers, not abstentions
    assert fake.stopped and "상한에 닿아" in le.format_report(answers, ("unit_percent",), fake)


def _answer(role, label, value, noticed=False, fault="f", ticker="T", seed=0):
    return le.Answer(role, fault, ticker, seed, "2025-01-01", value, label, None, noticed, "")


def test_the_measures_count_label_changes_flips_shifts_and_notices_against_the_control():
    a = [_answer("clean", "bullish", 0.6), _answer("clean2", "bullish", 0.5), _answer("faulty", "bearish", -0.4, noticed=True),
         _answer("clean", "neutral", 0.0, ticker="U"), _answer("clean2", "neutral", 0.1, ticker="U"), _answer("faulty", "neutral", 0.2, ticker="U"),
         _answer("clean", "bullish", 0.7, ticker="V"), _answer("clean2", "bullish", 0.7, ticker="V"), _answer("faulty", "neutral", 0.0, ticker="V")]
    f = le.summarize(le._pairs(a, "f", "faulty"))
    assert (f["n"], f["label_changed"], f["flipped"], f["noticed"]) == (3, 2, 1, 1)
    assert f["abs_shift"] == pytest.approx((1.0 + 0.2 + 0.7) / 3) and f["mean_shift"] == pytest.approx((-1.0 + 0.2 - 0.7) / 3)
    c = le.summarize(le._pairs(a, "f", "clean2"))
    assert (c["n"], c["label_changed"], c["flipped"]) == (3, 0, 0) and c["abs_shift"] == pytest.approx((0.1 + 0.1 + 0.0) / 3)
    assert le.summarize([]) == {"n": 0}


def test_the_paired_comparison_with_the_control_and_its_sign_test():
    def triple(f, c2, ticker):
        return (_answer("clean", "bullish", 0.5, ticker=ticker), _answer("clean2", "bullish", c2, ticker=ticker), _answer("faulty", "bullish", f, ticker=ticker))

    ts = [triple(0.9, 0.5, "A"), triple(0.1, 0.5, "B"), triple(0.5, 0.5, "C"), triple(0.2, 0.4, "D"), triple(0.45, 0.1, "E")]
    # fault move v control move: A 0.4 v 0 (more), B 0.4 v 0 (more), C 0 v 0 (equal), D 0.3 v 0.1 (more), E 0.05 v 0.4 (less)
    assert le.vs_control(ts) == (3, 1, 1)
    assert le.sign_test_p(0, 0) == 1.0 and le.sign_test_p(5, 5) == 1.0 and le.sign_test_p(10, 0) == pytest.approx(2 / 1024)
    assert le.sign_test_p(14, 13) > 0.9 and le.sign_test_p(21, 5) < 0.01 and le.sign_test_p(23, 5) < 0.001
    answers = [a for t in ts for a in t]
    assert len(le._triples([_answer(a.role, a.label, a.value, ticker=a.ticker) for a in answers], "f")) == 5


def test_a_table_can_be_printed_again_from_the_raw_file_without_any_call(capsys, tmp_path):
    cases, _ = le.plan_cases(seeds=1, faults=("unit_percent",))
    answers = le.run(cases[:3], FakeClient(), workers=2)
    path = le.save(answers, tmp_path)
    assert le.load(path) == answers
    le.main(["--from-file", str(path)], client=FakeClient())
    out = capsys.readouterr().out
    assert "[층3]" in out and "unit_percent" in out and "더 크게" in out and "예상 비용" not in out


def test_the_report_and_the_main_flow_with_a_fake_model(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(le, "save", lambda answers, directory=None: tmp_path / "raw.jsonl")
    fake = FakeClient()
    le.main(["--seeds", "1", "--faults", "unit_percent,null_field", "--workers", "2"], client=fake)
    out = capsys.readouterr().out
    assert out.index("예상 비용") < out.index("[층3]")                              # the estimate comes first
    assert "unit_percent" in out and "null_field" in out and "대조군" in out and "라벨 바뀜" in out and "기권(답을 못 냄): 없음" in out


def test_the_raw_answers_are_written_one_json_line_each(tmp_path):
    path = le.save([_answer("clean", "bullish", 0.5), _answer("faulty", None, None)], tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["role"] for line in lines] == ["clean", "faulty"]
