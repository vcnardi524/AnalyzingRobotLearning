"""Prompt construction. The prompt is part of the model's input distribution
(and later the GRPO training distribution): bump PROMPT_VERSION on any change.

Messages are plain chat messages; each LLM backend renders them with the
tokenizer's chat template so both backends see identical prompt text/tokens.
"""

from __future__ import annotations

import json

from environments.observation_encoder import grid_legend
from runner.config import EnvConfig, HISTORY_FORMATS  # noqa: F401  (re-exported)

PROMPT_VERSION = "v7"  # v1: text obs only; v2: grid/text obs, neutral CoT example; v3: cell-code dictionary;
                       # v4: history_format "pairs" (previous views + actions); "actions" reproduces v3 exactly;
                       # v5: obs_format "full_grid" + history_format "none" (grid/text prompts unchanged from v4)
                       # v6: obs_format "full_text" (all earlier prompts unchanged)
                       # v7: answer_example "neutral" (default): the answer format shows {"action": "ACTION_NAME"}
                       #     instead of the concrete {"action": "MOVE_FORWARD"}, which small models copied;
                       #     answer_example "move_forward" reproduces v6 exactly


ACTION_DESCRIPTIONS = {
    "TURN_LEFT": "turn 90 degrees to your left (counterclockwise)",
    "TURN_RIGHT": "turn 90 degrees to your right (clockwise)",
    "MOVE_FORWARD": "move one cell forward, in the direction you face",
    "PICKUP": "pick up the object in front of you",
    "DROP": "drop the object you are carrying",
    "TOGGLE": "open or close the door or box in front of you",
    "DONE": "declare that you are done",
}

_SYSTEM_BASE = """You are an agent in a 2D grid world. Each turn you get {inputs}. {vision} To "go to" an object, you must end up in the cell next to it while facing it.
{obs_legend}
Available actions:
{actions}
"""

_OBS_WHAT = {"grid": "a map of what you currently see", "text": "a description of what you currently see",
             "full_grid": "a map of the whole room", "full_text": "a description of the whole room"}
_OBS_HEADER = {"grid": "Current view (north is up):", "text": "Current observation:",
               "full_grid": "Current map (north is up):",
               "full_text": "Current state (north is up):"}  # exactly the wording of the tested prompt
_OBS_NOUN = {"grid": "view", "text": "observation", "full_grid": "map", "full_text": "state"}
_VISION = {
    "partial": "You only see a 7x7 area: up to 6 cells ahead of you and up to 3 cells to each side. "
               "You cannot see behind you or through walls.",
    "full": "You see the whole room, including your own position and the direction you face.",
}
_HISTORY_WHAT = {"actions": "your recent actions",
                 "pairs": "your last few steps (what you saw at each step and the action you took)"}
_GRID_LEGEND = """
The map is drawn with north at the top and east to the right. Every map cell is one of these 2-character codes:
{codes}
MOVE_FORWARD moves you one cell in the direction your arrow points.
""".format(codes=json.dumps(grid_legend(), indent=0))

_FORMAT_ACTION_ONLY = {
    "neutral": """Respond with exactly one action as JSON and nothing else, in this format:
{"action": "ACTION_NAME"}
where ACTION_NAME is one of the available actions above.""",
    "move_forward": """Respond with exactly one action as JSON and nothing else, for example:
{"action": "MOVE_FORWARD"}""",  # v1-v6
}

_FORMAT_REASONING = """First think briefly inside <think></think> tags, then give exactly one action as JSON on the last line, in this format:
<think>your reasoning</think>
{"action": "ACTION_NAME"}"""


def system_prompt(allowed_actions: tuple[str, ...] | list[str], reasoning: bool, obs_format: str = "grid",
                  history_format: str = "pairs", answer_example: str = EnvConfig.answer_example) -> str:
    actions = "\n".join(f"- {a}: {ACTION_DESCRIPTIONS[a]}" for a in allowed_actions)
    fmt = _FORMAT_REASONING if reasoning else _FORMAT_ACTION_ONLY[answer_example]
    legend = _GRID_LEGEND if obs_format in ("grid", "full_grid") else ""
    if history_format == "none":
        inputs = f"a mission and {_OBS_WHAT[obs_format]}"
    else:
        inputs = f"a mission, {_OBS_WHAT[obs_format]}, and {_HISTORY_WHAT[history_format]}"
    vision = _VISION["full" if obs_format in ("full_grid", "full_text") else "partial"]
    return _SYSTEM_BASE.format(inputs=inputs, vision=vision, obs_legend=legend, actions=actions) + "\n" + fmt


def build_messages(
    instruction: str,
    obs_text: str,
    history: list[tuple[str, str]],
    step: int,
    allowed_actions: tuple[str, ...] | list[str],
    reasoning: bool,
    history_len: int | None = EnvConfig.history_len,
    correction: str | None = None,
    obs_format: str = EnvConfig.obs_format,
    history_format: str = EnvConfig.history_format,
    answer_example: str = EnvConfig.answer_example,
) -> list[dict[str, str]]:
    """history: (obs_text, action_name) for every previously executed step, oldest first.

    history_len: None = every previous step (default); N = only the last N steps.

    history_format "pairs": those steps are shown as the view the agent had and the action it took,
    oldest first, BEFORE the current view (append-only -- with full history it never slides -- which
    keeps vLLM's prefix cache effective). "actions": only the action names after the
    current view (exactly the v3 prompt).
    """
    recent = list(history) if history_len is None else (history[-history_len:] if history_len > 0 else [])
    first_t = len(history) - len(recent)
    if history_format == "none":
        user = f"Mission: {instruction}\n\n{_OBS_HEADER[obs_format]}\n{obs_text}"
    elif history_format == "actions":
        names = [a for _, a in recent]
        if not names:
            hist = "Previous actions: none"
        elif len(names) < len(history):
            hist = f"Previous actions (last {len(names)} of {len(history)}, oldest first): " + ", ".join(names)
        else:
            hist = "Previous actions (oldest first): " + ", ".join(names)
        user = f"Mission: {instruction}\n\nStep: {step}\n\n{_OBS_HEADER[obs_format]}\n{obs_text}\n\n{hist}"
    elif history_format == "pairs":
        noun = _OBS_NOUN[obs_format]
        if not recent:
            hist = "Previous steps: none"
        else:
            head = (f"Previous steps (last {len(recent)} of {len(history)}, oldest first):"
                    if len(recent) < len(history) else "Previous steps (oldest first):")
            blocks = [f"Step {first_t + i} {noun}:\n{o}\nStep {first_t + i} action: {a}"
                      for i, (o, a) in enumerate(recent)]
            hist = head + "\n\n" + "\n\n".join(blocks)
        current = _OBS_HEADER[obs_format].replace("Current ", f"Current step {step} ", 1)
        user = f"Mission: {instruction}\n\n{hist}\n\n{current}\n{obs_text}"
    else:
        raise ValueError(f"unknown history format {history_format!r}; expected one of {HISTORY_FORMATS}")
    if correction:
        user += f"\n\n{correction}"
    return [
        {"role": "system", "content": system_prompt(allowed_actions, reasoning, obs_format, history_format,
                                                    answer_example)},
        {"role": "user", "content": user},
    ]


def correction_message(raw_output: str, error: str, reasoning: bool,
                       answer_example: str = EnvConfig.answer_example) -> str:
    snippet = raw_output.strip()
    if len(snippet) > 200:
        snippet = snippet[:200] + "..."
    fmt = "<think>...</think> followed by" if reasoning else "only"
    example = "MOVE_FORWARD" if answer_example == "move_forward" else "ACTION_NAME"
    return (
        f"Your previous response was invalid ({error}): {snippet!r}\n"
        f"Respond again with {fmt} a JSON object like {{\"action\": \"{example}\"}} "
        f"using one of the available actions."
    )
