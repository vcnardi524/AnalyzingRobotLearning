"""Parse and validate the model's action output.

Expected output: a JSON object ``{"action": "<NAME>"}``. In reasoning mode the
JSON comes after a ``<think>...</think>`` block. Parsing rules:

1. Split off the thought: text inside ``<think>...</think>`` is the thought; the
   JSON is searched for only *after* ``</think>``. An unterminated ``<think>``
   (e.g. the model ran out of tokens) leaves nothing to parse -> ``no_json``.
2. Take the *last* flat ``{...}`` object in the remaining text and ``json.loads`` it.
3. Read the ``action`` key, strip + upper-case it, and require an exact match
   with a known action name that is also in ``allowed``.

There is no fuzzy matching: anything else is an explicit, logged failure with
one of the reasons in ``PARSE_ERRORS``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from minigrid.core.actions import Actions

from runner.config import ALL_ACTIONS

ACTION_NAMES: dict[str, int] = {
    "TURN_LEFT": int(Actions.left),
    "TURN_RIGHT": int(Actions.right),
    "MOVE_FORWARD": int(Actions.forward),
    "PICKUP": int(Actions.pickup),
    "DROP": int(Actions.drop),
    "TOGGLE": int(Actions.toggle),
    "DONE": int(Actions.done),
}
assert tuple(ACTION_NAMES) == ALL_ACTIONS, "runner/config.py ALL_ACTIONS must match ACTION_NAMES"

PARSE_ERRORS = ("no_json", "bad_json", "missing_key", "unknown_action", "disallowed_action")

_JSON_OBJ = re.compile(r"\{[^{}]*\}")


@dataclass(frozen=True)
class ParseResult:
    ok: bool
    action_name: str | None = None
    action_id: int | None = None
    error: str | None = None
    thought: str | None = None


def split_thought(text: str) -> tuple[str | None, str]:
    """Return (thought, remainder). The remainder is where the JSON must be."""
    if "</think>" in text:
        before, after = text.split("</think>", 1)
        thought = before.split("<think>", 1)[1] if "<think>" in before else before
        return thought.strip(), after
    if "<think>" in text:  # unterminated thought: no answer was produced
        return text.split("<think>", 1)[1].strip(), ""
    return None, text


def parse(text: str, allowed: tuple[str, ...] | list[str] = ALL_ACTIONS) -> ParseResult:
    thought, rest = split_thought(text)
    candidates = _JSON_OBJ.findall(rest)
    if not candidates:
        return ParseResult(False, error="no_json", thought=thought)
    try:
        obj = json.loads(candidates[-1])
    except json.JSONDecodeError:
        return ParseResult(False, error="bad_json", thought=thought)
    if not isinstance(obj, dict) or "action" not in obj:
        return ParseResult(False, error="missing_key", thought=thought)
    name = str(obj["action"]).strip().upper()
    if name not in ACTION_NAMES:
        return ParseResult(False, error="unknown_action", thought=thought)
    if name not in allowed:
        return ParseResult(False, error="disallowed_action", thought=thought)
    return ParseResult(True, name, ACTION_NAMES[name], thought=thought)
