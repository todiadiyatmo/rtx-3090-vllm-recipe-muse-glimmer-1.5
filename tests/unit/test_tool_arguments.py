"""Tool arguments declared as strings reach the client as strings."""

import json

import pytest
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.tool_parsers import ToolParserManager


@pytest.mark.parametrize("value", ['{\n  "name": "app"\n}', "[1, 2]", "12345", "1.10", "true", "null", "plain text"])
def test_string_argument_keeps_its_text(value):
    properties = {"content": {"type": "string"}, "limit": {"type": "integer"}}
    function = {"name": "write", "parameters": {"type": "object", "properties": properties}}
    request = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "x"}],
        tools=[{"type": "function", "function": function}],
    )
    output = (
        ' to=write<|message|><atem:function_calls>\n<atem:invoke name="write">\n'
        f'<atem:parameter name="content">{value}</atem:parameter>\n'
        '<atem:parameter name="limit">25</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    )
    parser = ToolParserManager.get_tool_parser("muse_glimmer")(object(), request.tools)
    (call,) = parser.extract_tool_calls(output, request).tool_calls
    assert json.loads(call.function.arguments) == {"content": value, "limit": 25}
