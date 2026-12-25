"""One-off LLM requests about a media file, answered as plain data: a yes/no
question (the LLM question of classifier rules) and a free-text prompt (one
round of the media chat). Used by the MCP tools of both session kinds.

Input the caller got wrong (missing file, empty text) raises ValueError. A
request that reached the LLM layer and failed (LLM switched off, server
unreachable, unreadable media) comes back with "error" set.
"""

from __future__ import annotations

import os
import time

from Weidr.utils.logging_setup import get_logger

logger = get_logger("llm_media_query")


def _check_input(media_path: str, text: str, what: str) -> str:
    if not media_path or not os.path.isfile(media_path):
        raise ValueError(f"not a file: {media_path}")
    text = (text or "").strip()
    if not text:
        raise ValueError(f"{what} is empty")
    return text


def ask_yes_no(media_path: str, question: str, model: str = "", use_cache: bool = True) -> dict:
    """Ask *question* about the whole file, as an LLM question rule does.

    "answer" is "yes", "no", or null when there was no answer ("error" set)
    or the reply was neither ("unclear" true; "refused" true as well when
    the model declined). "confidence" is the probability of the answer where
    the server reports logprobs.
    """
    from Weidr.compare.llm_question import ask_about_media

    question = _check_input(media_path, question, "question")
    outcome = ask_about_media(media_path, question, model=(model or "").strip(), use_cache=use_cache)
    result = {
        "media_path": media_path,
        "answer": None,
        "unclear": False,
        "refused": False,
        "confidence": None,
        "raw": None,
        "cached": outcome.cached,
        # Requests made: more than 1 when a refusal or an unclear reply was
        # asked again; "model" is the one that gave the last reply.
        "attempts": outcome.attempts,
        "model": outcome.model or None,
        "seconds": round(outcome.seconds, 2) if outcome.seconds else None,
        "error": outcome.error or None,
    }
    if outcome.answer is not None:
        verdict = outcome.answer.answer
        result.update(
            answer=None if verdict is None else ("yes" if verdict else "no"),
            unclear=verdict is None,
            refused=outcome.answer.refused,
            confidence=outcome.answer.confidence,
            raw=outcome.answer.raw,
        )
    return result


def ask_free_text(
    media_path: str, prompt: str, model: str = "",
    include_metadata: bool = False, include_reasoning: bool = False,
) -> dict:
    """Send *prompt* with the whole file to the chat LLM and return its
    answer, as one round of the media chat with no earlier turns.

    *include_metadata* puts the file name, pixel size and generation prompt
    before the prompt. "sent_as" says how the file went: "image", "frames"
    (with "frame_count") or "video".
    """
    from extensions.llm import GenerationRequest, PRIORITY_INTERACTIVE
    from Weidr.utils.llm_config import PURPOSE_CHAT, get_llm_client
    from Weidr.utils.llm_media import media_attachment
    from Weidr.utils.media_chat import MediaChatSession, describe_media

    prompt = _check_input(media_path, prompt, "prompt")
    result = {
        "media_path": media_path,
        "text": None,
        "model": None,
        "truncated": False,
        "sent_as": None,
        "frame_count": 0,
        "seconds": None,
        "error": None,
    }
    if include_reasoning:
        result["reasoning"] = None
    started = time.monotonic()
    try:
        client = get_llm_client(PURPOSE_CHAT)
        session = MediaChatSession()
        session.add_user_turn(prompt, media_path,
                              context_text=describe_media(media_path) if include_metadata else "")
        messages = session.build_messages(lambda path: media_attachment(path, client))
        attachment = session.attachment_for(media_path, lambda path: media_attachment(path, client))
        result["sent_as"] = ("video" if attachment.as_video
                             else "frames" if attachment.frame_count else "image")
        result["frame_count"] = attachment.frame_count
        generated = client.generate(
            GenerationRequest(messages, model=(model or "").strip() or None, stream=False,
                              session_id=session.session_id),
            priority=PRIORITY_INTERACTIVE,
        )
    except Exception as e:
        logger.debug("LLM prompt on %s failed: %s", media_path, e, exc_info=True)
        result["error"] = str(e) or type(e).__name__
        result["seconds"] = round(time.monotonic() - started, 2)
        return result
    result.update(
        text=session.add_assistant_turn(generated.text).text,
        model=generated.model or None,
        truncated=generated.truncated,
        seconds=round(time.monotonic() - started, 2),
    )
    if include_reasoning:
        result["reasoning"] = generated.reasoning or None
    return result
