from agent_memory.protocols import CompletionResult


def test_completion_result_defaults() -> None:
    result = CompletionResult(content="hello")

    assert result.content == "hello"
    assert result.usage is None
    assert result.finish_reason == "stop"


def test_completion_result_preserves_usage() -> None:
    usage = {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}

    result = CompletionResult(content="world", usage=usage, finish_reason="end_turn")

    assert result.content == "world"
    assert result.usage == usage
    assert result.finish_reason == "end_turn"
