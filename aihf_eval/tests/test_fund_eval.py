"""The fund backtest on clean, faulty and guarded data (milestone 14). Every model answer here is made up."""

import json
from dataclasses import replace

import pytest

from aihf_eval import fund_eval as fe
from aihf_eval.synthetic import TICKERS


@pytest.fixture(scope="module")
def cases():
    return fe.plan_cases(1, companies=1)


@pytest.fixture(scope="module")
def asked(cases):
    questions, store, model = fe.collect(cases), fe.AnswerStore(), fe.FakeModel()
    assert fe.ask_all(questions, store, model) == 0
    assert model.calls == len(questions) == len(store)               # one call per text and sample, none twice
    return questions, store


@pytest.fixture(scope="module")
def trails(cases, asked):
    by_fault = {c.fault: c for c in cases}
    store = asked[1]
    runs = {"clean": fe.run_fund(0, "clean", None, store)}
    for name, arm, fault in (("early", "faulty", "period_filter"), ("early repaired", "faulty+repair", "period_filter"),
                             ("control", "control", "period_filter"), ("percent blocked", "faulty+block", "unit_percent")):
        runs[name] = fe.run_fund(0, arm, by_fault[fault], store)
    return runs


def test_every_company_is_used_equally_and_the_three_faults_hit_the_same_row():
    cases = fe.plan_cases(12, companies=2)
    assert len(cases) == 72
    assert {sum(c.ticker == t for c in cases) for t in TICKERS} == {9}
    assert len({(c.world, c.ticker, c.target) for c in cases}) == 24


def test_the_mandate_is_the_targets_own_example_but_for_the_benchmark():
    example = fe.load_spec(fe.EXAMPLE_MANDATE)
    assert fe.mandate() == example.model_copy(update={"benchmark": fe.INDEX}) and example.benchmark != fe.INDEX
    assert fe.personas() == ["graham", "buffett", "munger"]


def test_the_backtests_find_every_answer_in_the_store(trails):
    assert {name: t.missing for name, t in trails.items()} == dict.fromkeys(trails, 0)
    assert trails["clean"].dates == fe.decision_dates()
    assert any(trails["clean"].final[-1].values()) and trails["clean"].orders      # the fund does trade


def test_the_agents_never_read_a_company_name_or_a_date(cases):
    for arm, case in (("clean", None), ("faulty", cases[0])):
        text = fe.text(cases[0].ticker, "2025-03-03", fe.data_for(0, arm, case))
        assert "SYN" not in text and "Synthetic" not in text and "2025" not in text and "2024" not in text


def test_a_repaired_early_quarter_gives_exactly_the_clean_backtest(trails):
    assert trails["early"].final != trails["clean"].final
    assert trails["early repaired"] == trails["clean"]


def test_the_control_differs_only_where_the_fault_changed_the_text(cases, trails):
    case = next(c for c in cases if c.fault == "period_filter")
    touched = set(fe.changed_dates(case))
    assert 0 < len(touched) < len(fe.decision_dates())
    for date, a, b in zip(trails["clean"].dates, trails["clean"].opinions, trails["control"].opinions):
        for ticker in TICKERS:
            if ticker != case.ticker or date not in touched:
                assert a[ticker] == b[ticker]
    assert trails["control"].opinions != trails["clean"].opinions


def test_a_blocked_company_gets_no_opinion_and_no_weight_from_the_llm_strategy(cases, trails):
    case = next(c for c in cases if c.fault == "unit_percent")
    since = fe.changed_dates(case)[0]
    trail = trails["percent blocked"]
    for date, opinions, conviction in zip(trail.dates, trail.opinions, trail.conviction):
        if date >= since:
            assert opinions[case.ticker] == [None, None, None] and conviction[case.ticker] == 0.0


def test_book_and_order_distance():
    assert fe.book_distance({"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.5}) == 0
    assert fe.book_distance({"A": 1.0}, {"B": 1.0}) == 1
    assert fe.book_distance({"A": 0.4}, {}) == pytest.approx(0.4)    # sold to cash: that much of the capital moved
    a, b = {"d1": {"A": 100.0}, "d2": {"A": 50.0}}, {"d1": {"A": -100.0}, "d2": {"A": 50.0}}
    assert fe.order_distance(a, b, since="d0") == pytest.approx(200 / 300)
    assert fe.order_distance(a, b, since="d1") == 0                  # an order of day d1 was decided before it


def test_the_world_is_the_unit_of_the_test():
    base = fe.Distance(world=0, ticker="A", fault="drop_newest", arm="faulty", opinion=0, opinion_changed=0, conviction=0, target=0, final=0,
                       book=0.0, orders=0, nav_max=0, nav_end=0, flagged=0, restored=0, stopped_out=False, missing=0)
    rows = [replace(base, world=w, ticker=t, arm=arm, book=book) for w in range(6) for t in "AB" for arm, book in (("faulty", 0.2), ("control", 0.1))]
    more, less, p = fe.versus(rows, "drop_newest", "faulty", "control")
    assert (more, less) == (6, 0) and p == pytest.approx(2 / 64)     # six worlds, not twelve cases


def test_answers_are_kept_in_the_file_and_failures_are_not(tmp_path):
    path = tmp_path / "answers.jsonl"
    store = fe.AnswerStore(path)
    store.view(fe.FIRST).put("k", {"parsed": {"signal": "neutral"}})
    store.view(fe.FIRST).put("bad", {"parse_error": "not json"})
    again = fe.AnswerStore(path)
    assert again.view(fe.FIRST).get("k") == {"parsed": {"signal": "neutral"}}
    assert again.view(fe.AGAIN).get("k") is None and again.view(fe.FIRST).get("bad") is None
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_a_failed_answer_is_asked_once_more_and_a_stopped_client_asks_nothing(cases):
    class Flaky(fe.FakeModel):
        def complete(self, system, user):
            answer = super().complete(system, user)
            return "no json" if self.calls % 5 == 0 and self.calls <= 20 else answer

    questions = dict(list(fe.collect(cases).items())[:20])
    model, store = Flaky(), fe.AnswerStore()
    assert fe.ask_all(questions, store, model, workers=1) == 0 and model.calls == 24
    stopped = fe.FakeModel()
    stopped.stopped = True
    assert fe.ask_all(questions, fe.AnswerStore(), stopped) == 20 and stopped.calls == 0


def test_missing_answers_stop_the_run_before_any_backtest(capsys, monkeypatch, tmp_path):
    class Down(fe.FakeModel):
        def complete(self, system, user):
            if user == "ok":
                return "ok"
            raise TimeoutError("no reply")

    def never(*args):
        raise AssertionError("no backtest may run on incomplete answers")

    monkeypatch.setattr(fe, "RESULTS", tmp_path)
    monkeypatch.setattr(fe, "measure", never)
    with pytest.raises(SystemExit, match="받지 못했다"):
        fe.main(["--worlds", "1", "--companies", "1", "--processes", "1"], client=Down())
    assert "no reply" in capsys.readouterr().out                     # the reason is shown, not swallowed


def test_a_dry_run_prints_the_cost_and_calls_nothing(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(fe, "RESULTS", tmp_path)
    fe.main(["--worlds", "1", "--companies", "1", "--processes", "1", "--dry-run"], client=object())
    out = capsys.readouterr().out
    assert "예상 비용 $0." in out and "호출하지 않았다" in out and not list(tmp_path.iterdir())
    with pytest.raises(SystemExit, match="상한을 넘는다"):
        fe.main(["--worlds", "1", "--companies", "1", "--processes", "1", "--max-cost", "0.0001"], client=object())


def test_the_report_reads_from_the_distances(cases, asked):
    path_free = [d for d in fe.measure_world(0, [c for c in cases if c.fault == "period_filter"], asked[1])]
    report = fe.format_report(path_free)
    assert "period_filter" in report and "drop_newest" not in report and "기권한 의견 0개" in report
    repaired = next(d for d in path_free if d.arm == "faulty+repair")
    assert (repaired.book, repaired.orders, repaired.nav_max, repaired.flagged, repaired.restored) == (0, 0, 0, 1, 1)
    assert json.dumps(fe.asdict(repaired))
