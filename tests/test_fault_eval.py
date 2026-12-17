from tax_agent.evaluation import fault_eval
from tax_agent.evaluation.fault_eval import Outcome, evaluate, false_alarms
from tax_agent.faults import FAULTS


def outcome(**kw):
    return Outcome(**{"seed": 0, "fault": "missing", "topic": "card", "truth": 100, "faulty": 100, "input_changed": True, **kw})


def test_the_layer_says_where_the_fault_stopped():
    assert outcome(input_changed=False).layer == "aggregation"
    assert outcome(input_changed=True, faulty=100).layer == "rules"
    assert outcome(input_changed=True, faulty=60).layer == "deduction" and outcome(faulty=60).error == -40


def test_a_fault_is_noticed_only_by_the_check_meant_for_it():
    assert outcome(fault="duplicate", flagged=("duplicate",)).noticed
    assert not outcome(fault="duplicate", flagged=("duplicate",)).unexpected
    assert not outcome(fault="unit", flagged=("recurring_gap",)).noticed  # some other check fired
    assert outcome(fault="unit", flagged=("recurring_gap",)).unexpected
    assert outcome(fault="unit", flagged=("amount_outlier", "recurring_gap")).noticed
    assert not outcome(fault="refund_unapplied", flagged=("duplicate",)).noticed  # nothing is meant to notice it
    assert not outcome(fault="duplicate").noticed and not outcome(fault="duplicate").unexpected


def test_a_row_from_the_year_before_never_gets_past_the_aggregation_and_is_always_noticed():
    outcomes = evaluate(users=10, faults=("out_of_year",))
    assert outcomes and all(o.layer == "aggregation" and o.error == 0 and o.noticed for o in outcomes)


def test_a_slip_in_one_row_never_moves_the_deduction_the_wrong_way():
    outcomes = evaluate(users=40)
    assert {o.fault for o in outcomes} == set(FAULTS)
    for o in outcomes:
        if o.fault in ("missing", "unit"):
            assert o.error <= 0, o  # less counted spending cannot raise a deduction
        if o.fault in ("duplicate", "refund_unapplied"):
            assert o.error >= 0, o  # more counted spending cannot lower it


def test_some_faults_get_through_to_the_deduction_and_some_are_absorbed_by_the_rules():
    layers = {o.layer for o in evaluate(users=40, faults=("missing", "duplicate"))}
    assert "deduction" in layers  # otherwise the measurement would say nothing


def test_what_the_row_checks_can_and_cannot_see():
    outcomes = evaluate(users=40)
    by_fault = {f: [o for o in outcomes if o.fault == f] for f in FAULTS}
    assert not any(o.noticed for o in by_fault["refund_unapplied"])  # an absent cancellation leaves nothing to see
    assert {o.topic for o in by_fault["missing"] if o.noticed} <= {"rent"}  # only a monthly payment has a gap to see
    assert sum(o.noticed for o in by_fault["duplicate"]) >= 0.95 * len(by_fault["duplicate"])
    assert sum(o.noticed for o in by_fault["unit"]) >= 0.9 * len(by_fault["unit"])


def test_false_alarms_count_the_flags_a_clean_export_gets():
    flagged_users, by_check = false_alarms(users=30)
    assert 0 <= flagged_users <= 30 and flagged_users <= sum(by_check.values())
    assert false_alarms(users=30) == (flagged_users, by_check)


def test_the_numbers_are_reproducible():
    assert evaluate(users=8) == evaluate(users=8)


def test_main_prints_the_header_before_the_table_and_needs_no_model(capsys):
    fault_eval.main(["--users", "5"])
    out = capsys.readouterr().out
    assert out.index("cost: $0") < out.index("결함 한 건이 어디서 멈추고 누가 알아챘는가")
    assert all(fault in out for fault in FAULTS) and "모델 호출 없음" in out
    assert "조용한 오류" in out and "깨끗한 내보내기의 경고(오탐)" in out
