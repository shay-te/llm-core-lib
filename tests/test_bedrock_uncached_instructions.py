"""``uncached_instructions``: a second system text after the cache point, on every round; none leaves the system
as it was. Real ``BedrockConnection``, the SDK client mocked (``tests/mock/bedrock_client``)."""
from __future__ import annotations

import unittest

from llm_core_lib.connections.bedrock_connection import CACHE_POINT
from llm_core_lib.connections.bedrock_connection_factory import BedrockConnectionFactory

from tests.helpers.chat_with_tools_helpers import RecordingInvokeTool, sample_openai_tools
from tests.mock.bedrock_client import (
    MockBedrockClient,
    make_bedrock_end_turn_response,
    make_bedrock_tool_use_response,
)

FIXED_INSTRUCTIONS = 'you are helpful'
TURN_INSTRUCTIONS = 'Skills:\n- follow-up: after a first date'


def _connection(client: MockBedrockClient):
    return BedrockConnectionFactory({
        'region': 'us-east-1',
        'model': 'anthropic.claude-3',
        'vision_model': 'anthropic.claude-3',
        'embedding_model': 'titan',
        'max_tokens': 4096,
        'temperature': 0.0,
        'client': client,
    }).get()


class TestBedrockUncachedInstructions(unittest.TestCase):

    def _run(self, client: MockBedrockClient, uncached_instructions=None):
        kwargs = {}
        if uncached_instructions is not None:
            kwargs['uncached_instructions'] = uncached_instructions
        _connection(client).chat_with_tools(
            input_messages=[{'role': 'user', 'content': [{'text': 'hi'}]}],
            tools=sample_openai_tools(),
            instructions=FIXED_INSTRUCTIONS,
            invoke_tool=RecordingInvokeTool(),
            **kwargs,
        )

    def test_turn_text_goes_after_the_cache_point_on_every_round(self):
        client = MockBedrockClient(converse_script=[
            make_bedrock_tool_use_response(name='list_packages', tool_input={}, tool_use_id='tu_1'),
            make_bedrock_end_turn_response('done'),
        ])

        self._run(client, TURN_INSTRUCTIONS)

        expected = [{'text': FIXED_INSTRUCTIONS}, CACHE_POINT, {'text': TURN_INSTRUCTIONS}]
        self.assertEqual([call['system'] for call in client.converse_calls], [expected, expected])

    def test_without_turn_text_the_system_is_unchanged(self):
        client = MockBedrockClient(converse_script=[make_bedrock_end_turn_response('done')])

        self._run(client)

        self.assertEqual(client.converse_calls[0]['system'], [{'text': FIXED_INSTRUCTIONS}, CACHE_POINT])

    def test_empty_turn_text_adds_no_block(self):
        client = MockBedrockClient(converse_script=[make_bedrock_end_turn_response('done')])

        self._run(client, '')

        self.assertEqual(client.converse_calls[0]['system'], [{'text': FIXED_INSTRUCTIONS}, CACHE_POINT])


if __name__ == '__main__':
    unittest.main()
