from dataclasses import asdict

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import Field

from tax_agent.agent import ask, build_agent
from tax_agent.llm import DEFAULT_MODEL, get_model
from tax_agent.mock_api.source import MockDataSource


class ScriptedModel(GenericFakeChatModel):
    """Replays scripted AI messages (no API call) and records what it was shown."""

    seen: list = Field(default_factory=list)
    model: str = "claude-haiku-5-5"  # the CLI reads the model name from the model object
    bound: list = Field(default_factory=list)  # names of the tools the agent bound to the model

    def bind_tools(self, tools, **kwargs):
        self.bound = [t.name for t in tools]
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def run(script: list, question: str = "카드 공제 얼마야?"):
    model = ScriptedModel(messages=iter(script))
    agent = build_agent(MockDataSource(), "user_a", model=model, variant="calculator")  # the step-by-step agent
    return model, ask(agent, question)


def test_agent_follows_the_tool_sequence_and_returns_the_answer():
    spending = asdict(MockDataSource().get_card_spending("user_a", 2025))
    model, messages = run([
        call("get_user_profile", {"user_id": "user_a"}, "1"),
        call("get_card_spending", {"user_id": "user_a", "year": 2025}, "2"),
        call("calc_deduction", {"item": "card", "gross_salary": 68_000_000, "data": spending}, "3"),
        AIMessage(content="카드 소득공제는 530만원입니다."),
    ])
    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
    assert [m.name for m in tool_messages] == ["get_user_profile", "get_card_spending", "calc_deduction"]
    assert "5300000" in tool_messages[-1].content  # the calculator's result reached the model
    assert messages[-1].text == "카드 소득공제는 530만원입니다."
    assert "user_a" in model.seen[0][0].content  # system prompt carries the user id


def test_tool_errors_go_back_to_the_model_instead_of_crashing():
    _, messages = run([
        call("calc_deduction", {"item": "education", "gross_salary": 68_000_000, "data": {}}, "1"),
        AIMessage(content="교육비는 아직 지원하지 않습니다."),
    ])
    tool_message = next(m for m in messages if isinstance(m, ToolMessage))
    assert tool_message.status == "error" and "unsupported item" in tool_message.content
    assert messages[-1].text == "교육비는 아직 지원하지 않습니다."


def test_the_control_agent_has_no_calculator_tool_and_the_rules_in_its_prompt():
    control = ScriptedModel(messages=iter([AIMessage(content="ok")]))
    ask(build_agent(MockDataSource(), "user_a", model=control, variant="no_calculator"), "hi")
    assert "calc_deduction" not in control.bound and "get_card_spending" in control.bound
    system = control.seen[0][0].content
    assert "There is no calculator tool" in system and "Minimum usage = 25%" in system

    normal = ScriptedModel(messages=iter([AIMessage(content="ok")]))
    ask(build_agent(MockDataSource(), "user_a", model=normal, variant="calculator"), "hi")
    assert "calc_deduction" in normal.bound
    assert "Minimum usage" not in normal.seen[0][0].content  # the normal agent is not given the rules


def test_model_name_priority(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")  # constructing the client makes no request
    monkeypatch.setenv("TAX_AGENT_MODEL", "")  # empty, not deleted: load_dotenv would refill a deleted one from .env
    assert get_model().model == DEFAULT_MODEL
    monkeypatch.setenv("TAX_AGENT_MODEL", "from-env")
    assert get_model().model == "from-env"
    assert get_model("from-arg").model == "from-arg"


def test_the_combined_agent_has_one_tool_and_answers_after_one_tool_round():
    model = ScriptedModel(messages=iter([
        call("compute_deduction", {"user_id": "user_a", "item": "card"}, "1"),
        AIMessage(content="카드 소득공제는 530만 원입니다."),
    ]))
    messages = ask(build_agent(MockDataSource(), "user_a", model=model, variant="combined"), "카드 공제 얼마야?")
    assert model.bound == ["compute_deduction"]
    assert "compute_deduction" in model.seen[0][0].content and "get_user_profile" not in model.seen[0][0].content
    assert "5300000" in next(m for m in messages if isinstance(m, ToolMessage)).content
    assert len(model.seen) == 2  # two model calls: ask for the tool, explain the result


def test_an_unknown_variant_is_refused():
    with pytest.raises(ValueError):
        build_agent(MockDataSource(), "user_a", model=ScriptedModel(messages=iter([])), variant="fast")


def test_the_default_agent_is_the_combined_one():
    model = ScriptedModel(messages=iter([AIMessage(content="ok")]))
    ask(build_agent(MockDataSource(), "user_a", model=model), "hi")
    assert model.bound == ["compute_deduction"]


def test_a_provider_prefix_picks_the_openai_client_and_keeps_the_bare_id(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")  # constructing the client makes no request
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("TAX_AGENT_MODEL", "")
    model = get_model("openai:some-model")
    assert type(model).__name__ == "ChatOpenAI" and model.model == "some-model"  # the bare id is what results record
    assert type(get_model("anthropic:claude-haiku-5-5")).__name__ == "ChatAnthropic"
    assert type(get_model("claude-haiku-5-5")).__name__ == "ChatAnthropic"
    with pytest.raises(ValueError):
        get_model("someone-else:some-model")


def test_the_checked_agent_hears_the_warnings_and_only_it_has_the_rule_for_them():
    from tax_agent.datasource import UserProfile
    from tax_agent.transactions import Transaction
    from tax_agent.validate import CheckedDataSource

    rows = [Transaction("2025-03-01", 30_000, "가게", "credit", "general")] * 2
    source = CheckedDataSource(UserProfile("u1", 60_000_000, False), rows)
    seen = {}
    for variant in ("checked", "combined"):
        model = ScriptedModel(messages=iter([call("compute_deduction", {"user_id": "u1", "item": "card"}, "1"), AIMessage(content="끝")]))
        messages = ask(build_agent(source, "u1", model=model, variant=variant), "카드 공제 얼마야?")
        seen[variant] = (model.seen[0][0].content, next(m for m in messages if isinstance(m, ToolMessage)).content)
    assert "data_warnings" in seen["checked"][0] and "data_warnings" not in seen["combined"][0]
    assert '"data_warnings": ["possible duplicate' in seen["checked"][1]
    assert "data_warnings" not in seen["combined"][1]  # the combined agent's tool does not use the source's warnings
