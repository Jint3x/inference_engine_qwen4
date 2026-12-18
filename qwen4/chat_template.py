"""Qwen4 chat template, written by hand.

Turns a conversation (a list of OpenAI-style message dicts) into the exact
prompt Qwen4-35B-A3B was trained on.

The output is a list of ``Segment``s rather than one string. Each segment
says whether its text is *protocol* (special tokens such as ``<|im_start|>``
are recognized) or *data* (text written by a user, a tool or the model, where
special-token strings must stay plain text). Tokenizing each segment with its
own flag is what keeps a user from injecting control tokens.

Behavior matches Qwen's reference encoder (``encoding_qwen4.py`` in the
``Qwen/Qwen4-35B-A3B`` repo), checked by the tests in ``tests/``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Part 1. Control-token strings and the Segment type
# ---------------------------------------------------------------------------

IM_START = "<|im_start|>"  # id 248045: opens a turn
IM_END = "<|im_end|>"  # id 248046: closes a turn; also the stop token
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"  # ids 248068 / 248069
TOOL_CALL_OPEN, TOOL_CALL_CLOSE = "<tool_call>", "</tool_call>"  # 248058 / 248059
VISION_START, VISION_END = "<|vision_start|>", "<|vision_end|>"
IMAGE_PAD, VIDEO_PAD = "<|image_pad|>", "<|video_pad|>"
AUDIO_START, AUDIO_END, AUDIO_PAD = "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"


@dataclass
class Segment:
    """One piece of the rendered prompt.

    text:    the characters of this piece.
    special: True  -> protocol text; special-token strings become control tokens.
             False -> data; every character is tokenized as ordinary text.
    tag:     where the piece came from (for debugging and the visualizer).
    """

    text: str
    special: bool
    tag: str = ""

    def __repr__(self) -> str:
        kind = "PROTO" if self.special else "DATA "
        return f"{kind} {self.tag:<14} {self.text!r}"


class _Builder:
    """Collects segments. Empty text is dropped, as in the reference encoder."""

    def __init__(self) -> None:
        self.segments: list[Segment] = []

    def proto(self, text: str, tag: str) -> None:
        if text:
            self.segments.append(Segment(text, True, tag))

    def data(self, text: str, tag: str) -> None:
        if text:
            self.segments.append(Segment(text, False, tag))


# ---------------------------------------------------------------------------
# Part 2. Thinking settings
# ---------------------------------------------------------------------------

REASONING_EFFORTS = ("xhigh", "high", "low", "off")


def resolve_reasoning_effort(
    enable_thinking: bool | None = None, reasoning_effort: str | None = None
) -> str:
    """Combine the two user-facing switches into one effort level.

    ``enable_thinking`` is the older on/off switch; ``reasoning_effort`` is the
    newer four-level one. Either may be left as None. Contradictions
    (thinking on + effort "off", or thinking off + any other effort) are errors
    rather than a silent guess.
    """
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise ValueError(f"enable_thinking must be True, False or None, got {enable_thinking!r}")
    if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"reasoning_effort must be one of {REASONING_EFFORTS}, got {reasoning_effort!r}")

    if enable_thinking is None:
        return reasoning_effort or "high"
    if enable_thinking:
        if reasoning_effort == "off":
            raise ValueError("conflicting settings: enable_thinking=True with reasoning_effort='off'")
        return reasoning_effort or "high"
    if reasoning_effort not in (None, "off"):
        raise ValueError(f"conflicting settings: enable_thinking=False with reasoning_effort={reasoning_effort!r}")
    return "off"


# ---------------------------------------------------------------------------
# Part 3. Normalizing the message list
# ---------------------------------------------------------------------------

ROLES = ("system", "user", "assistant", "tool")


def normalize_messages(messages: list[dict], *, preserve_thinking: bool | None = True) -> list[dict]:
    """Return a cleaned copy of ``messages``; the input is not modified.

    1. ``developer`` (newer OpenAI name) becomes ``system``.
    2. Unknown roles are rejected.
    3. ``reasoning`` is accepted as another name for ``reasoning_content``.
    4. With ``preserve_thinking=False``, assistant reasoning before the last
       user message is emptied (the answers themselves are kept).
    5. Each run of tool results is put in the order of the calls that
       produced them.
    """
    if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
        raise ValueError(f"preserve_thinking must be True, False or None, got {preserve_thinking!r}")
    if preserve_thinking is None:
        preserve_thinking = True

    msgs = [dict(m) for m in messages]  # shallow copies: we only replace top-level keys
    for m in msgs:
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("role") not in ROLES:
            raise ValueError(f"unsupported role {m.get('role')!r}; expected one of {ROLES} or 'developer'")
        if "reasoning_content" not in m and "reasoning" in m:
            m["reasoning_content"] = m.pop("reasoning")

    if not preserve_thinking:
        # With no user message at all there is no "earlier task" boundary,
        # so everything is kept.
        last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)
        for i, m in enumerate(msgs):
            if i < last_user and m["role"] == "assistant":
                m["reasoning_content"] = ""

    return _reorder_tool_results(msgs)


def _call_positions(tool_calls: Any) -> dict[str, int]:
    """Map each tool call id to its position in the assistant's list of calls."""
    positions: dict[str, int] = {}
    if not isinstance(tool_calls, list):
        return positions
    for pos, call in enumerate(tool_calls):
        if isinstance(call, dict) and call.get("id") is not None:
            positions.setdefault(str(call["id"]), pos)  # duplicate ids: first one wins
    return positions


def _reorder_tool_results(msgs: list[dict]) -> list[dict]:
    """Sort each run of consecutive tool messages into call order.

    Results are matched to calls by ``tool_call_id`` (``id`` is accepted too).
    If any result in a run can't be matched, the run is left exactly as given:
    a partial reorder would be a guess.
    """
    out: list[dict] = []
    positions: dict[str, int] = {}
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if m["role"] != "tool":
            if m["role"] == "assistant":
                positions = _call_positions(m.get("tool_calls"))
            out.append(m)
            i += 1
            continue
        run = []
        while i < len(msgs) and msgs[i]["role"] == "tool":
            cid = msgs[i].get("tool_call_id", msgs[i].get("id"))
            run.append((positions.get(str(cid)) if cid is not None else None, len(run), msgs[i]))
            i += 1
        if all(pos is not None for pos, _, _ in run):
            run.sort(key=lambda t: (t[0], t[1]))  # stable: ties keep input order
        out.extend(m for _, _, m in run)
    return out


# ---------------------------------------------------------------------------
# Part 4. Rendering each kind of turn
# ---------------------------------------------------------------------------

def _as_text(value: Any) -> str:
    """Strings stay as they are; anything else becomes JSON (non-ASCII kept)."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _render_content(b: _Builder, content: Any, tag: str) -> None:
    """Message content: a string, or a list of parts (text, image, video, audio).

    Text is always data. Media becomes placeholder control tokens; the vision
    or audio encoder later replaces the pad token with real embeddings.
    """
    if content is None:
        return
    if isinstance(content, str):
        b.data(content, tag)
        return
    if isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                b.data(part, tag)
                continue
            kind = part.get("type")
            if kind == "text":
                b.data(part.get("text", ""), tag)
            elif kind in ("image", "image_url"):
                b.proto(VISION_START + IMAGE_PAD + VISION_END, tag + "/image")
            elif kind in ("video", "video_url"):
                b.proto(VISION_START + VIDEO_PAD + VISION_END, tag + "/video")
            elif kind in ("audio", "audio_url"):
                b.proto(AUDIO_START + AUDIO_PAD + AUDIO_END, tag + "/audio")
            else:
                raise ValueError(f"unsupported content part type {kind!r}")
        return
    b.data(_as_text(content), tag)  # e.g. a dict: rendered as JSON


def _normalize_tools(tools: list | None) -> list[dict]:
    """Accept the three common tool-schema shapes; output the OpenAI shape."""
    out = []
    for t in tools or []:
        if not isinstance(t, dict):
            raise ValueError(f"unsupported tool spec {t!r}")
        if t.get("type") == "function" and "function" in t:
            out.append(t)
        elif "function" in t:
            out.append({"type": "function", "function": t["function"]})
        else:  # a bare function schema
            out.append({"type": "function", "function": t})
    return out


def _render_tools_block(b: _Builder, tools: list[dict]) -> None:
    """The tool catalogue, placed inside the first system turn."""
    b.proto(
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n",
        "tools/intro",
    )
    for t in tools:
        b.data(json.dumps(t, ensure_ascii=False), "tools/schema")  # schemas are data
        b.proto("\n", "tools/sep")
    b.proto("</tools>\n\nIf you choose to call a function, use exactly this format:\n", "tools/outro")
    b.proto(TOOL_CALL_OPEN + "\n", "tools/example")
    b.data(
        "<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n",
        "tools/example",
    )
    b.proto(TOOL_CALL_CLOSE, "tools/example")


def _render_system(b: _Builder, m: dict, tools: list[dict] | None) -> None:
    b.proto(IM_START + "system\n", "system")
    before = len(b.segments)
    _render_content(b, m.get("content"), "system/text")
    if tools:
        if len(b.segments) > before:  # a blank line only if there was text first
            b.proto("\n\n", "system")
        _render_tools_block(b, tools)
    b.proto(IM_END + "\n", "system")


def _render_user(b: _Builder, m: dict) -> None:
    b.proto(IM_START + "user\n", "user")
    _render_content(b, m.get("content"), "user/text")
    b.proto(IM_END + "\n", "user")


def _render_tool_result(b: _Builder, m: dict) -> None:
    # The call id is not rendered: order (Part 3) is what links result to call.
    b.proto(IM_START + "tool\n", "tool")
    _render_content(b, m.get("content"), "tool/text")
    b.proto("\n" + IM_END + "\n", "tool")


def _tool_call_fields(call: dict) -> tuple[str, Any]:
    if isinstance(call.get("function"), dict):
        return call["function"].get("name", ""), call["function"].get("arguments")
    return call.get("name", ""), call.get("arguments")


def _argument_pairs(arguments: Any) -> list[tuple[str, Any]]:
    """Tool-call arguments as an ordered list of (name, value).

    Accepts a dict (Hugging Face style), a JSON string (OpenAI API style) or
    a list of dicts. Invalid JSON is an error rather than a silent guess.
    """
    if arguments is None:
        return []
    if isinstance(arguments, str):
        if not arguments.strip():
            return []
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as e:
            raise ValueError(f"tool arguments are not valid JSON: {arguments!r}") from e
    if isinstance(arguments, dict):
        return list(arguments.items())
    if isinstance(arguments, list) and all(isinstance(x, dict) for x in arguments):
        return [kv for x in arguments for kv in x.items()]
    raise ValueError(f"unsupported tool arguments {arguments!r}")


def _render_tool_call(b: _Builder, call: dict) -> None:
    name, arguments = _tool_call_fields(call)
    body = f"<function={name}>\n"
    for key, value in _argument_pairs(arguments):
        body += f"<parameter={_as_text(key)}>\n{_as_text(value)}\n</parameter>\n"
    body += "</function>\n"
    b.proto(TOOL_CALL_OPEN + "\n", "assistant/call")
    b.data(body, "assistant/call")  # one segment: see the note in Part 4 walkthrough
    b.proto(TOOL_CALL_CLOSE, "assistant/call")


def _reasoning_text(reasoning: Any) -> str:
    if reasoning is None:
        return ""
    if isinstance(reasoning, str):
        return reasoning
    if isinstance(reasoning, list):
        out = []
        for part in reasoning:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type") in (None, "text"):
                out.append(part.get("text", ""))
            else:
                out.append(_as_text(part))
        return "".join(out)
    return _as_text(reasoning)


def _render_assistant(b: _Builder, m: dict) -> None:
    """A past assistant turn: <think>reasoning</think>answer[tool calls]<|im_end|>"""
    b.proto(IM_START + "assistant\n", "assistant")

    content = _Builder()
    _render_content(content, m.get("content"), "assistant/text")
    # Trim whitespace at the outer edges of the answer text only (stopping at
    # the first media placeholder), so re-sending the same history always
    # gives the same tokens.
    for seg in content.segments:
        if seg.special:
            break
        seg.text = seg.text.lstrip()
        if seg.text:
            break
    for seg in reversed(content.segments):
        if seg.special:
            break
        seg.text = seg.text.rstrip()
        if seg.text:
            break

    b.proto(THINK_OPEN, "assistant/think")
    b.data(_reasoning_text(m.get("reasoning_content")).strip(), "assistant/think")
    b.proto(THINK_CLOSE, "assistant/think")
    b.segments.extend(s for s in content.segments if s.text)
    for call in m.get("tool_calls") or []:
        _render_tool_call(b, call)
    b.proto(IM_END, "assistant")
    b.proto("\n", "assistant")


# ---------------------------------------------------------------------------
# Part 5. The whole prompt
# ---------------------------------------------------------------------------

def render(
    messages: list[dict],
    tools: list | None = None,
    *,
    add_generation_prompt: bool = True,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = True,
) -> list[Segment]:
    """Conversation -> list of segments, in the exact Qwen4 training format.

    add_generation_prompt: end with an open assistant turn, so the model's
        next tokens are its reply. Use False only to render a finished
        conversation (for example, to inspect history).
    """
    effort = resolve_reasoning_effort(enable_thinking, reasoning_effort)
    msgs = normalize_messages(messages, preserve_thinking=preserve_thinking)
    tools_norm = _normalize_tools(tools)

    # Every prompt starts with a system turn that sets the reasoning effort.
    # The tool catalogue goes inside that same first turn. A caller's own
    # system prompt follows as a separate system turn.
    msgs.insert(0, {"role": "system", "content": f"Reasoning effort is set to {effort}."})

    b = _Builder()
    for i, m in enumerate(msgs):
        role = m["role"]
        if role == "system":
            _render_system(b, m, tools_norm if i == 0 else None)
        elif role == "user":
            _render_user(b, m)
        elif role == "assistant":
            _render_assistant(b, m)
        else:
            _render_tool_result(b, m)

    if add_generation_prompt:
        b.proto(IM_START + "assistant\n", "generation")
        # The prompt ends *inside* an open think block (no newline after it),
        # so the model's first token is either reasoning or an immediate
        # </think>. With effort "off" we close the block for it.
        b.proto(THINK_OPEN, "generation")
        if effort == "off":
            b.proto(THINK_CLOSE, "generation")
    return b.segments


def to_text(segments: list[Segment]) -> str:
    """The prompt as one string, for reading and debugging only.

    Never tokenize this string: it has lost the protocol/data distinction.
    Use ``to_token_ids`` instead.
    """
    return "".join(s.text for s in segments)


def to_token_ids(segments: list[Segment], tokenizer: Any) -> list[int]:
    """Segments -> token ids.

    ``tokenizer.encode(text, allow_special=bool)`` must return a list of ids.
    Protocol segments are encoded with special tokens recognized; data
    segments with special tokens treated as plain text.
    """
    ids: list[int] = []
    for s in segments:
        ids.extend(tokenizer.encode(s.text, allow_special=s.special))
    return ids
