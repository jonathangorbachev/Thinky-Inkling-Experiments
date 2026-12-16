"""Reasoning tag parsing, visible-answer stripping, and Qwen/K2 -> Inkling tag translation.

Exact Inkling-2-Mini completion format (verified on 768/768 Phase 0 rollouts where
`unsloth/Inkling-2-Mini-unsloth-bnb-4bit`'s `apply_chat_template(..., add_generation_prompt=True)`
already appends `<|message_model|>` to the prompt):

  With thinking + answer (completed):
    <|content_thinking|>{thinking}<|end_message|><|message_model|><|content_text|>{answer}<|end_message|><|content_model_end_sampling|>

  Answer only (no thinking, completed):
    <|content_text|>{answer}<|end_message|><|content_model_end_sampling|>

  Truncated mid-thinking:
    <|content_thinking|>{thinking}

  Truncated mid-answer:
    <|content_thinking|>{thinking}<|end_message|><|message_model|><|content_text|>{answer}
"""
from __future__ import annotations

import re
from dataclasses import dataclass

INKLING_MSG_MODEL = "<|message_model|>"
INKLING_THINK = "<|content_thinking|>"
INKLING_TEXT = "<|content_text|>"
INKLING_END_MSG = "<|end_message|>"
INKLING_END_SAMPLING = "<|content_model_end_sampling|>"

QWEN_EOS_TOKENS = ("<|im_end|>", "<|endoftext|>")
K2_EOS_TOKENS = ("<|ifm|im_end|>", "<|ifm|endoftext|>")
K2_THINK_PAIRS = (
    ("<ifm|think_faster>", "</ifm|think_faster>"),
    ("<ifm|think_fast>", "</ifm|think_fast>"),
    ("<ifm|think>", "</ifm|think>"),
)


@dataclass(frozen=True)
class ParsedCompletion:
    thinking: str
    visible_answer: str
    finished_normally: bool
    has_thinking_tag: bool
    thinking_closed: bool


def parse_inkling_completion(raw_completion: str) -> ParsedCompletion:
    """Parse an Inkling-2-Mini completion into (thinking, visible_answer)."""
    finished = INKLING_END_SAMPLING in raw_completion
    text = raw_completion.replace(INKLING_END_SAMPLING, "")

    thinking = ""
    visible = ""
    has_think = INKLING_THINK in text
    think_closed = False

    if has_think:
        after_think = text.split(INKLING_THINK, 1)[1]
        if INKLING_END_MSG in after_think:
            thinking, remainder = after_think.split(INKLING_END_MSG, 1)
            think_closed = True
            if INKLING_TEXT in remainder:
                after_text = remainder.split(INKLING_TEXT, 1)[1]
                visible = after_text.split(INKLING_END_MSG, 1)[0]
            else:
                visible = ""
        else:
            thinking = after_think
            visible = ""
    elif INKLING_TEXT in text:
        after_text = text.split(INKLING_TEXT, 1)[1]
        visible = after_text.split(INKLING_END_MSG, 1)[0]
        think_closed = True
    else:
        visible = re.sub(r"<\|[^|]+\|>", "", text)
        think_closed = True

    return ParsedCompletion(
        thinking=thinking,
        visible_answer=visible.strip(),
        finished_normally=finished,
        has_thinking_tag=has_think,
        thinking_closed=think_closed,
    )


def parse_qwen_completion(raw_completion: str, finish_reason: str | None = None) -> ParsedCompletion:
    """Parse a Qwen3 completion (<think>...</think>...) into (thinking, visible_answer)."""
    finished = any(tok in raw_completion for tok in QWEN_EOS_TOKENS)
    if finish_reason == "stop":
        finished = True
    elif finish_reason == "length":
        finished = False

    text = raw_completion
    for tok in QWEN_EOS_TOKENS:
        text = text.replace(tok, "")

    has_think = "<think>" in text
    think_closed = False
    thinking = ""
    visible = ""

    if has_think:
        after_open = text.split("<think>", 1)[1]
        if "</think>" in after_open:
            thinking, after_close = after_open.split("</think>", 1)
            think_closed = True
            thinking = thinking.strip()
            visible = after_close.strip()
        else:
            thinking = after_open.lstrip("\n")
            visible = ""
            finished = False
    elif "</think>" in text:
        thinking, after_close = text.split("</think>", 1)
        has_think = True
        think_closed = True
        thinking = thinking.strip()
        visible = after_close.strip()
    else:
        think_closed = True
        visible = text.strip()

    return ParsedCompletion(
        thinking=thinking,
        visible_answer=visible,
        finished_normally=finished,
        has_thinking_tag=has_think,
        thinking_closed=think_closed,
    )


def parse_k2_completion(raw_completion: str, finish_reason: str | None = None) -> ParsedCompletion:
    """Parse a K2-Horizon completion into (thinking, visible_answer).

    Note: K2-Horizon's `chat_template.jinja` appends `<|ifm|im_start|>assistant\\n<ifm|think[_fast|_faster]>\\n`
    to the prompt when `add_generation_prompt=True`, so completions typically begin INSIDE thinking
    and close with `</ifm|think[_fast|_faster]>{visible_answer}<|ifm|im_end|>`.
    """
    finished = any(tok in raw_completion for tok in K2_EOS_TOKENS)
    if finish_reason == "stop":
        finished = True
    elif finish_reason == "length":
        finished = False

    text = raw_completion
    for tok in K2_EOS_TOKENS:
        text = text.replace(tok, "")

    # 1. Explicit open+close pair in completion
    for open_tag, close_tag in K2_THINK_PAIRS:
        if open_tag in text:
            after_open = text.split(open_tag, 1)[1]
            if close_tag in after_open:
                thinking, after_close = after_open.split(close_tag, 1)
                return ParsedCompletion(
                    thinking=thinking.strip(),
                    visible_answer=after_close.strip(),
                    finished_normally=finished,
                    has_thinking_tag=True,
                    thinking_closed=True,
                )
            return ParsedCompletion(
                thinking=after_open.lstrip("\n"),
                visible_answer="",
                finished_normally=False,
                has_thinking_tag=True,
                thinking_closed=False,
            )

    # 2. Standard K2 case: opening tag was in prompt, closing tag appears in completion.
    # Use rsplit in case the model emits a spurious second closing tag, and strip any stray tags.
    for _, close_tag in K2_THINK_PAIRS:
        if close_tag in text:
            thinking, after_close = text.rsplit(close_tag, 1)
            for ot, ct in K2_THINK_PAIRS:
                thinking = thinking.replace(ot, "").replace(ct, "")
                after_close = after_close.replace(ot, "").replace(ct, "")
            return ParsedCompletion(
                thinking=thinking.strip(),
                visible_answer=after_close.strip(),
                finished_normally=finished,
                has_thinking_tag=True,
                thinking_closed=True,
            )

    # 3. No closing tag: K2 prompt opened thinking and completion truncated mid-thought
    return ParsedCompletion(
        thinking=text.lstrip("\n"),
        visible_answer="",
        finished_normally=False,
        has_thinking_tag=True,
        thinking_closed=False,
    )


def extract_visible_answer(raw_completion: str, model_family: str = "auto") -> str:
    """Strip ALL chain-of-thought tags so rubric judges NEVER see thinking content."""
    if model_family == "inkling" or (
        model_family == "auto"
        and (INKLING_THINK in raw_completion or INKLING_TEXT in raw_completion or INKLING_MSG_MODEL in raw_completion)
    ):
        return parse_inkling_completion(raw_completion).visible_answer
    if model_family == "k2" or (
        model_family == "auto"
        and (any(c in raw_completion for _, c in K2_THINK_PAIRS) or any(t in raw_completion for t in K2_EOS_TOKENS))
    ):
        return parse_k2_completion(raw_completion).visible_answer
    if model_family == "qwen" or (
        model_family == "auto"
        and ("<think>" in raw_completion or "</think>" in raw_completion or "<|im_end|>" in raw_completion)
    ):
        return parse_qwen_completion(raw_completion).visible_answer
    return raw_completion.strip()


def _format_parsed_as_inkling(parsed: ParsedCompletion, include_leading_role: bool = False) -> str:
    lead = INKLING_MSG_MODEL if include_leading_role else ""
    if parsed.has_thinking_tag and not parsed.thinking_closed:
        return f"{lead}{INKLING_THINK}{parsed.thinking}"

    parts: list[str] = []
    if parsed.thinking:
        parts.append(f"{lead}{INKLING_THINK}{parsed.thinking}{INKLING_END_MSG}")

    if parsed.visible_answer or not parts:
        text_prefix = INKLING_MSG_MODEL if parts else lead
        if parsed.finished_normally:
            parts.append(f"{text_prefix}{INKLING_TEXT}{parsed.visible_answer}{INKLING_END_MSG}")
        else:
            parts.append(f"{text_prefix}{INKLING_TEXT}{parsed.visible_answer}")

    if parsed.finished_normally:
        parts.append(INKLING_END_SAMPLING)

    return "".join(parts)


def translate_qwen_to_inkling(
    raw_qwen_completion: str,
    finish_reason: str | None = None,
    include_leading_role: bool = False,
) -> str:
    return _format_parsed_as_inkling(
        parse_qwen_completion(raw_qwen_completion, finish_reason=finish_reason),
        include_leading_role=include_leading_role,
    )


def translate_k2_to_inkling(
    raw_k2_completion: str,
    finish_reason: str | None = None,
    include_leading_role: bool = False,
) -> str:
    return _format_parsed_as_inkling(
        parse_k2_completion(raw_k2_completion, finish_reason=finish_reason),
        include_leading_role=include_leading_role,
    )


def translate_to_inkling(
    raw_completion: str,
    source_model: str,
    finish_reason: str | None = None,
    include_leading_role: bool = False,
) -> str:
    if source_model == "qwen":
        return translate_qwen_to_inkling(raw_completion, finish_reason, include_leading_role)
    if source_model == "k2":
        return translate_k2_to_inkling(raw_completion, finish_reason, include_leading_role)
    return raw_completion


def verify_translation_roundtrip(
    raw_completion: str,
    finish_reason: str | None = None,
    source_model: str = "qwen",
) -> dict:
    """Round-trip check: Qwen/K2 -> Inkling -> parse_inkling matches parsed source losslessly."""
    src = (
        parse_k2_completion(raw_completion, finish_reason=finish_reason)
        if source_model == "k2"
        else parse_qwen_completion(raw_completion, finish_reason=finish_reason)
    )
    translated = translate_to_inkling(raw_completion, source_model=source_model, finish_reason=finish_reason)
    ink = parse_inkling_completion(translated)
    thinking_match = src.thinking.strip() == ink.thinking.strip()
    answer_match = src.visible_answer.strip() == ink.visible_answer.strip()
    finish_match = src.finished_normally == ink.finished_normally
    forbidden = ("<think>", "</think>", "<|im_end|>", "<ifm|think", "</ifm|think", "<|ifm|im_end|>")
    no_leaked_tags = all(tok not in translated for tok in forbidden)
    return {
        "ok": thinking_match and answer_match and finish_match and no_leaked_tags,
        "thinking_match": thinking_match,
        "answer_match": answer_match,
        "finish_match": finish_match,
        "no_leaked_tags": no_leaked_tags,
        "translated": translated,
    }
