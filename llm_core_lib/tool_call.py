"""Typed representation of a tool invocation from the LLM.

``ToolCall`` is the single struct that travels from the raw Bedrock response
through the tool-call loop to the ``invoke_tool`` callback.  Optional
``units`` and ``model`` fields carry router metadata from the tool-schema
definition so callers never touch the raw ``'units'`` / ``'model'`` dict
keys directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class ToolCall:
    """A single tool invocation.

    Parsed from an LLM response (Bedrock ``toolUse`` block).  ``units`` and
    ``model`` are optional — they come from the tool-schema definition, not
    from the LLM response, and are populated by the caller after parsing.
    """

    name: str
    tool_use_id: str
    input: Dict[str, Any] = field(default_factory=dict)
    units: Optional[int] = None
    model: Optional[str] = None

    # ------------------------------------------------------------------ #
    # Parsing                                                               #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_bedrock_block(cls, block: Any) -> Optional['ToolCall']:
        """Parse a Bedrock Converse content block.

        Returns a ``ToolCall`` when the block carries a ``toolUse`` payload,
        or ``None`` for every other block type (text, toolResult, …).
        """
        if not isinstance(block, dict):
            return None
        tool_use = block.get('toolUse')
        if not isinstance(tool_use, dict):
            return None
        return cls(
            name=tool_use.get('name', ''),
            tool_use_id=tool_use.get('toolUseId', ''),
            input=tool_use.get('input') or {},
        )

    # ------------------------------------------------------------------ #
    # Serialisation helpers                                                 #
    # ------------------------------------------------------------------ #

    def to_bedrock_result_block(self, result_text: str) -> dict:
        """Build the Bedrock Converse ``toolResult`` content block."""
        return {
            'toolResult': {
                'toolUseId': self.tool_use_id,
                'content': [{'text': result_text}],
            }
        }

    # ------------------------------------------------------------------ #
    # Block-type predicates (static, so callers avoid raw key checks)      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def is_tool_block(block: Any) -> bool:
        """True when a Bedrock content block is tool plumbing (toolUse or toolResult)."""
        return isinstance(block, dict) and ('toolUse' in block or 'toolResult' in block)
