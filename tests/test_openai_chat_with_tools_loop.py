"""``OpenAiConnection.chat_with_tools`` — multi-round tool-call loop.

The Connection drives the OpenAI Responses API. Each round either
produces a ``function_call`` (we run it via ``invoke_tool`` and feed
the result back) or a terminal ``message`` (we return). Capped by
``max_tool_call_rounds`` so a misbehaving model can't pin a request.

Per the workspace-wide "one TestCase per file" rule (see this repo's
``AGENTS.md``), this file owns exactly one TestCase. Shared fixtures
live in ``chat_with_tools_helpers``; the SDK client comes from
``tests/mock/openai_client`` (the one legitimate mock surface).
"""
from __future__ import annotations

import logging
import unittest

from llm_core_lib.connections.openai_connection import OpenAiConnection
from llm_core_lib.connections.openai_connection_factory import OpenAiConnectionFactory

from tests.helpers.chat_with_tools_helpers import (
    RecordingInvokeTool,
    sample_openai_tools,
)
from tests.mock.openai_client import (
    MockOpenAIClient,
    make_openai_function_call_response,
    make_openai_message_response,
    make_openai_error_response,
    make_openai_incomplete_response,
)


def _real_connection(client: MockOpenAIClient, max_tokens: int = 4096) -> OpenAiConnection:
    """Build a real OpenAiConnection wrapping the mock SDK client.

    The factory does the config validation + builds the Connection —
    the same code path the registry uses at boot.
    """
    factory = OpenAiConnectionFactory({
        'model': 'gpt-4o-mini',
        'vision_model': 'gpt-4o-mini',
        'embedding_model': 'emb',
        'max_tokens': max_tokens,
        'temperature': 0.0,
        'api_key': 'sk-test',
        'client': client,
    })
    return factory.get()


class TestOpenAiChatWithToolsLoop(unittest.TestCase):

    def test_terminal_message_first_round_returns_immediately(self):
        client = MockOpenAIClient(responses_script=[
            make_openai_message_response('all done'),
        ])
        connection = _real_connection(client)
        invoke_tool = RecordingInvokeTool()

        response, messages = connection.chat_with_tools(
            input_messages=[{'role': 'user', 'content': 'hello'}],
            tools=sample_openai_tools(),
            instructions='you are helpful',
            invoke_tool=invoke_tool,
        )

        # Single round; no tool calls.
        self.assertEqual(len(client.responses_calls), 1)
        self.assertEqual(invoke_tool.calls, [])
        self.assertEqual(response.output[0].type, 'message')
        # The initial user message survives + the terminal assistant
        # message is appended (required for history persistence to
        # capture the assistant turn).
        self.assertEqual(messages[0], {'role': 'user', 'content': 'hello'})
        self.assertEqual(messages[-1].get('type'), 'message')

    def test_function_call_round_invokes_tool_then_returns_on_next_message(self):
        client = MockOpenAIClient(responses_script=[
            make_openai_function_call_response(
                name='list_packages',
                arguments='{"user_id": 42}',
                call_id='call_abc',
            ),
            make_openai_message_response('here are your packages'),
        ])
        connection = _real_connection(client)
        invoke_tool = RecordingInvokeTool(results=[{'packages': ['Gold']}])

        response, messages = connection.chat_with_tools(
            input_messages=[{'role': 'user', 'content': 'show me packages'}],
            tools=sample_openai_tools(),
            instructions='sys',
            invoke_tool=invoke_tool,
        )

        # Two rounds, one tool call.
        self.assertEqual(len(client.responses_calls), 2)
        self.assertEqual(invoke_tool.calls, [('list_packages', {'user_id': 42})])
        # The final response is the terminal message.
        self.assertEqual(response.output[0].type, 'message')
        # Messages list now carries: user prompt, function_call (as a
        # plain dict — SDK objects are normalised), function_call_output,
        # terminal assistant message.
        self.assertEqual(messages[0], {'role': 'user', 'content': 'show me packages'})
        # function_call_output is wrapped in <TOOL_DATA> markers + JSON.
        tool_output = next(m for m in messages if m.get('type') == 'function_call_output')
        self.assertEqual(tool_output['call_id'], 'call_abc')
        self.assertTrue(tool_output['output'].startswith('<TOOL_DATA>\n'))
        self.assertTrue(tool_output['output'].endswith('\n</TOOL_DATA>'))
        self.assertIn('"packages"', tool_output['output'])
        self.assertIn('"Gold"', tool_output['output'])
        # Terminal assistant message is the last item (was previously
        # dropped — locked here so a regression breaks the test).
        self.assertEqual(messages[-1].get('type'), 'message')

    def test_arguments_are_json_parsed_before_invoke_tool(self):
        # The OpenAI Responses API delivers ``arguments`` as a JSON
        # string; the connection must parse it into a dict before
        # calling ``invoke_tool``. ``invoke_tool`` receives a real dict.
        client = MockOpenAIClient(responses_script=[
            make_openai_function_call_response(
                name='list_packages', arguments='{"user_id": 7}', call_id='c',
            ),
            make_openai_message_response('done'),
        ])
        connection = _real_connection(client)
        invoke_tool = RecordingInvokeTool(results=['ok'])

        connection.chat_with_tools(
            input_messages=[],
            tools=sample_openai_tools(),
            instructions='sys',
            invoke_tool=invoke_tool,
        )

        self.assertEqual(invoke_tool.calls[0][1], {'user_id': 7})

    def test_error_response_returns_early_without_tool_calls(self):
        client = MockOpenAIClient(responses_script=[
            make_openai_error_response('rate limited'),
        ])
        connection = _real_connection(client)
        invoke_tool = RecordingInvokeTool()
        logger = logging.getLogger('test_openai_chat_with_tools_error')

        with self.assertLogs(logger, level='ERROR') as captured:
            response, _ = connection.chat_with_tools(
                input_messages=[],
                tools=sample_openai_tools(),
                instructions='sys',
                invoke_tool=invoke_tool,
                logger=logger,
            )

        self.assertEqual(len(client.responses_calls), 1)
        self.assertEqual(invoke_tool.calls, [])
        self.assertEqual(response.error.message, 'rate limited')
        self.assertTrue(any('rate limited' in line for line in captured.output))

    def test_unknown_response_item_type_is_logged_and_loop_returns(self):
        # Defensive: if the SDK ever returns an item with a type that's
        # neither ``function_call`` nor ``message``, the loop debug-logs
        # the unknown type and exits the round (next_input_messages
        # stays None -> return).
        from types import SimpleNamespace
        client = MockOpenAIClient(responses_script=[
            SimpleNamespace(error=None, output=[
                SimpleNamespace(type='reasoning'),  # not message, not function_call
            ]),
        ])
        connection = _real_connection(client)
        invoke_tool = RecordingInvokeTool()
        logger = logging.getLogger('test_openai_unknown_item_type')

        with self.assertLogs(logger, level='DEBUG') as captured:
            response, _ = connection.chat_with_tools(
                input_messages=[],
                tools=sample_openai_tools(),
                instructions='sys',
                invoke_tool=invoke_tool,
                logger=logger,
            )

        self.assertEqual(invoke_tool.calls, [])
        self.assertTrue(any('unknown response item type' in line for line in captured.output))

    def test_malformed_arguments_json_falls_back_to_empty_dict(self):
        # ``item.arguments`` is a JSON string; if the model emits
        # garbage (or empty / non-JSON), the connection parses leniently
        # — invoke_tool is still called with ``{}`` so the caller's
        # tool sees defaults rather than a crash mid-loop.
        client = MockOpenAIClient(responses_script=[
            make_openai_function_call_response(
                name='list_packages', arguments='this is not json',
                call_id='c',
            ),
            make_openai_message_response('done'),
        ])
        connection = _real_connection(client)
        invoke_tool = RecordingInvokeTool(results=['ok'])

        connection.chat_with_tools(
            input_messages=[],
            tools=sample_openai_tools(),
            instructions='sys',
            invoke_tool=invoke_tool,
        )

        self.assertEqual(invoke_tool.calls, [('list_packages', {})])

    def test_empty_arguments_string_falls_back_to_empty_dict(self):
        client = MockOpenAIClient(responses_script=[
            make_openai_function_call_response(
                name='list_packages', arguments='', call_id='c',
            ),
            make_openai_message_response('done'),
        ])
        connection = _real_connection(client)
        invoke_tool = RecordingInvokeTool(results=['ok'])

        connection.chat_with_tools(
            input_messages=[],
            tools=sample_openai_tools(),
            instructions='sys',
            invoke_tool=invoke_tool,
        )

        self.assertEqual(invoke_tool.calls, [('list_packages', {})])

    def test_dict_arguments_pass_through_without_json_parse(self):
        # Some SDK versions / mocks deliver ``arguments`` already as a
        # dict; the connection accepts that shape without re-parsing.
        from types import SimpleNamespace
        client = MockOpenAIClient(responses_script=[
            SimpleNamespace(error=None, output=[
                SimpleNamespace(
                    type='function_call',
                    name='list_packages',
                    arguments={'user_id': 5},
                    call_id='c',
                ),
            ]),
            make_openai_message_response('done'),
        ])
        connection = _real_connection(client)
        invoke_tool = RecordingInvokeTool(results=['ok'])

        connection.chat_with_tools(
            input_messages=[],
            tools=sample_openai_tools(),
            instructions='sys',
            invoke_tool=invoke_tool,
        )

        self.assertEqual(invoke_tool.calls, [('list_packages', {'user_id': 5})])

    def test_non_string_non_dict_arguments_fall_back_to_empty_dict(self):
        # ``arguments`` is None / int / other unexpected type — the
        # connection treats it as "no args" and the tool runs with {}.
        from types import SimpleNamespace
        client = MockOpenAIClient(responses_script=[
            SimpleNamespace(error=None, output=[
                SimpleNamespace(
                    type='function_call',
                    name='list_packages',
                    arguments=None,
                    call_id='c',
                ),
            ]),
            make_openai_message_response('done'),
        ])
        connection = _real_connection(client)
        invoke_tool = RecordingInvokeTool(results=['ok'])

        connection.chat_with_tools(
            input_messages=[],
            tools=sample_openai_tools(),
            instructions='sys',
            invoke_tool=invoke_tool,
        )

        self.assertEqual(invoke_tool.calls, [('list_packages', {})])

    def test_max_tool_call_rounds_cap_returns_in_flight_response(self):
        # Script: every round is a function_call. The loop hits the cap
        # and returns the last in-flight response WITHOUT calling more.
        many_function_calls = [
            make_openai_function_call_response(
                name='list_packages',
                arguments='{}',
                call_id=f'c{i}',
            )
            for i in range(10)
        ]
        client = MockOpenAIClient(responses_script=many_function_calls)
        connection = _real_connection(client)
        invoke_tool = RecordingInvokeTool(results=['x'] * 10)
        logger = logging.getLogger('test_openai_chat_with_tools_cap')

        with self.assertLogs(logger, level='WARNING') as captured:
            connection.chat_with_tools(
                input_messages=[],
                tools=sample_openai_tools(),
                instructions='sys',
                invoke_tool=invoke_tool,
                max_tool_call_rounds=3,
                logger=logger,
            )

        # Cap hit after 3 rounds.
        self.assertEqual(len(client.responses_calls), 3)
        self.assertEqual(len(invoke_tool.calls), 3)
        self.assertTrue(any('max_tool_call_rounds' in line for line in captured.output))


    def test_incomplete_reply_reports_usage_and_skips_tool(self):
        # When status='incomplete' the reply was cut off at max_output_tokens.
        # Usage must be reported (tokens are charged), but the function_call
        # in the output must never be executed.
        recorded_usage = []
        client = MockOpenAIClient(responses_script=[
            make_openai_incomplete_response(name='delete_user_comment', call_id='c1'),
        ])
        connection = _real_connection(client)
        invoke_tool = RecordingInvokeTool()

        with self.assertLogs(level='WARNING'):
            connection.chat_with_tools(
                input_messages=[],
                tools=sample_openai_tools(),
                instructions='sys',
                invoke_tool=invoke_tool,
                on_round_usage=recorded_usage.append,
            )

        # Usage was collected even though the reply was cut off.
        self.assertEqual(len(recorded_usage), 1)
        self.assertEqual(recorded_usage[0]['output_tokens'], 5)
        # The tool was never called.
        self.assertEqual(invoke_tool.calls, [])

    def test_max_output_tokens_passed_on_every_round(self):
        # The connection's max_tokens (4096) must be sent as max_output_tokens
        # in every responses.create call so the reply-length cap is enforced
        # even inside multi-round tool loops.
        client = MockOpenAIClient(responses_script=[
            make_openai_function_call_response(name='a_tool', call_id='c1'),
            make_openai_message_response('done'),
        ])
        connection = _real_connection(client)
        invoke_tool = RecordingInvokeTool()

        connection.chat_with_tools(
            input_messages=[],
            tools=sample_openai_tools(),
            instructions='sys',
            invoke_tool=invoke_tool,
        )

        self.assertEqual(len(client.responses_calls), 2)
        for call in client.responses_calls:
            self.assertEqual(call.get('max_output_tokens'), 4096)

    def test_zero_max_tokens_sends_no_output_cap(self):
        # max_tokens=0 means "let the model decide", as in complete_text: no cap on any round.
        client = MockOpenAIClient(responses_script=[
            make_openai_function_call_response(name='a_tool', call_id='c1'),
            make_openai_message_response('done'),
        ])
        connection = _real_connection(client, max_tokens=0)

        connection.chat_with_tools(
            input_messages=[],
            tools=sample_openai_tools(),
            instructions='sys',
            invoke_tool=RecordingInvokeTool(),
        )

        self.assertEqual(len(client.responses_calls), 2)
        for call in client.responses_calls:
            self.assertNotIn('max_output_tokens', call)

    def test_model_override_is_sent_on_each_round(self):
        # The caller's override (a tool's own model) replaces the connection model, as on Bedrock.
        client = MockOpenAIClient(responses_script=[
            make_openai_function_call_response(name='a_tool', call_id='c1'),
            make_openai_message_response('done'),
        ])
        connection = _real_connection(client)

        connection.chat_with_tools(
            input_messages=[],
            tools=sample_openai_tools(),
            instructions='sys',
            invoke_tool=RecordingInvokeTool(),
            get_model_override=lambda: 'cheap-model',
        )

        self.assertEqual([call.get('model') for call in client.responses_calls], ['cheap-model', 'cheap-model'])


if __name__ == '__main__':
    unittest.main()
