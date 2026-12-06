"""Bedrock Converse-API chat handler.

Messages are ``{'role', 'content': [<blocks>]}`` where each block is
``{'text'}``, ``{'toolUse'}``, or ``{'toolResult'}``. Stored verbatim.
"""
from __future__ import annotations

from typing import Any, Dict, List

from llm_core_lib.chat.chat_handler import ChatHandler
from llm_core_lib.chat.chat_history_store import (
    SENDER_ASSISTANT,
    SENDER_TOOL,
    SENDER_USER,
)


KIND_BEDROCK = 'main_chat_bedrock'


class BedrockChatHandler(ChatHandler):

    KIND = KIND_BEDROCK

    def build_user_prompt(self, command: str) -> Dict[str, Any]:
        return {'role': 'user', 'content': [{'text': command}]}

    def stored_to_input_message(self, stored_meta_data: Dict[str, Any]) -> Dict[str, Any]:
        return stored_meta_data

    def diff_new_messages(
        self,
        input_messages_before: List[Dict[str, Any]],
        final_messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        return list(final_messages[len(input_messages_before):])

    def extract_response_text(self, response: Any) -> str:
        if not isinstance(response, dict):
            return ''
        message = (response.get('output') or {}).get('message') or {}
        for block in message.get('content', []) or []:
            if isinstance(block, dict) and block.get('text'):
                return block['text']
        return ''

    def sender_for(self, message: Dict[str, Any]) -> str:
        content = message.get('content') or []
        # Bedrock's "user"-role follow-up carrying toolResult is tool
        # plumbing, not user input — classify accordingly.
        if isinstance(content, list) and any(
            isinstance(b, dict) and ('toolResult' in b or 'toolUse' in b)
            for b in content
        ):
            return SENDER_TOOL
        if message.get('role') == 'assistant':
            return SENDER_ASSISTANT
        return SENDER_USER
