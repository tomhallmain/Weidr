"""Backend for Ollama's native /api/chat, which keeps Ollama's own options
(think, format) that its OpenAI-compatible /v1 does not expose."""

from __future__ import annotations

import json
import threading
from typing import Iterator, List, Optional

from extensions.llm.backends.base import HealthStatus, to_base64
from extensions.llm.cancel import CancelToken
from extensions.llm.errors import LLMResponseException, LLMUnavailable
from extensions.llm.settings import AUTO, LLMSettings
from extensions.llm.transport import (
    HTTPStatusError,
    Opener,
    Transport,
    close_response,
    iter_lines,
    read_json,
)
from extensions.llm.types import (
    PART_IMAGE,
    ROLE_SYSTEM,
    BackendCapabilities,
    BackendEvent,
    Delta,
    Final,
    GenerationRequest,
    Message,
    Usage,
)
from utils.logging_setup import get_logger
from utils.translations import I18N

_ = I18N._

logger = get_logger("llm.ollama")

# Older Ollama versions, and models without reasoning, reject "think". A
# rejected request is retried once without it, which then stays off.
OPTIONAL_FIELDS = ("think",)


def _message(message: Message) -> dict:
    out = {"role": message.role, "content": message.text}
    media = message.media_parts
    if media:
        if message.role == ROLE_SYSTEM:
            raise ValueError("A system message cannot carry media")
        if any(p.kind != PART_IMAGE for p in media):
            raise LLMUnavailable(_("Ollama accepts images only, not video or documents"))
        out["images"] = [to_base64(p) for p in media]
    return out


def _usage(data: dict) -> Optional[Usage]:
    if "prompt_eval_count" not in data and "eval_count" not in data:
        return None
    return Usage(data.get("prompt_eval_count"), data.get("eval_count"))


def _delta(data: dict) -> Optional[Delta]:
    message = data.get("message") or {}
    text = message.get("content") or ""
    reasoning = message.get("thinking") or ""
    return Delta(text=text, reasoning=reasoning) if text or reasoning else None


class OllamaBackend:
    name = "ollama"

    def __init__(self, settings: LLMSettings, opener: Optional[Opener] = None) -> None:
        self._settings = settings
        self._transport = Transport(settings.resolved_base_url, settings.api_key, opener)
        self._think_rejected = False
        self._lock = threading.Lock()

    @property
    def capabilities(self) -> BackendCapabilities:
        s = self._settings
        return BackendCapabilities(
            streaming=True,
            json_mode=True,
            system_role=True,
            vision=s.supports_vision if s.supports_vision != AUTO else True,
            video=False,
            documents=False,
            separate_reasoning=True,
            reasoning_effort=not self._think_rejected,
            logprobs=False,
            list_models=True,
        )

    def build_payload(self, req: GenerationRequest, model: str, stream: bool) -> dict:
        payload = {
            "model": model,
            "messages": [_message(m) for m in req.messages],
            "stream": stream,
        }
        options = {}
        if req.max_tokens is not None:
            options["num_predict"] = req.max_tokens
        if req.temperature is not None:
            options["temperature"] = req.temperature
        if options:
            payload["options"] = options
        if req.json_mode:
            payload["format"] = "json"
        if req.reasoning_effort and not self._think_rejected:
            payload["think"] = req.reasoning_effort != "none"
        return payload

    def _open(self, req: GenerationRequest, model: str, stream: bool, timeout: float, cancel: CancelToken):
        url = self._transport.url("api/chat")
        payload = self.build_payload(req, model, stream)
        try:
            return self._transport.open(url, payload, timeout=timeout, cancel=cancel)
        except HTTPStatusError as e:
            if e.status not in (400, 422) or not any(f in payload for f in OPTIONAL_FIELDS):
                raise
            first_error = e
        with self._lock:
            self._think_rejected = True
        try:
            response = self._transport.open(
                url, self.build_payload(req, model, stream), timeout=timeout, cancel=cancel
            )
        except HTTPStatusError:
            with self._lock:
                self._think_rejected = False
            raise first_error
        logger.warning(_(
            "Ollama at {0} rejected the reasoning setting; sending requests without it"
        ).format(self._transport.base_url))
        return response

    def generate(
        self,
        req: GenerationRequest,
        *,
        model: str,
        stream: bool,
        timeout: float,
        cancel: CancelToken,
    ) -> Iterator[BackendEvent]:
        response = self._open(req, model, stream, timeout, cancel)
        try:
            if stream:
                yield from self._read_stream(response, cancel, timeout)
            else:
                data = read_json(response, self._transport.url("api/chat"))
                self._raise_for_error(data)
                delta = _delta(data)
                if delta is not None:
                    yield delta
                yield Final(data.get("done_reason"), _usage(data), data)
        finally:
            close_response(response)

    @staticmethod
    def _raise_for_error(data: dict) -> None:
        if isinstance(data, dict) and data.get("error"):
            raise LLMResponseException(_("Ollama reported an error: {0}").format(data["error"]))

    def _read_stream(self, response, cancel: CancelToken, timeout: float) -> Iterator[BackendEvent]:
        """NDJSON: one object per line, the last with "done": true."""
        for raw in iter_lines(response, cancel, timeout):
            raw = raw.strip()
            if not raw:
                continue
            try:
                data = json.loads(raw.decode("utf-8"))
            except ValueError as e:
                raise LLMResponseException(
                    _("Ollama sent a stream line that is not JSON: {0}").format(e)
                ) from e
            self._raise_for_error(data)
            delta = _delta(data)
            if delta is not None:
                yield delta
            if data.get("done"):
                yield Final(data.get("done_reason"), _usage(data), data)
                return
        yield Final(None, None, None)

    def list_models(self, *, timeout: float) -> List[str]:
        data = self._transport.get_json("api/tags", timeout=timeout)
        models = data.get("models") if isinstance(data, dict) else None
        return [m["name"] for m in models or [] if isinstance(m, dict) and m.get("name")]

    def health(self, *, timeout: float) -> HealthStatus:
        """Ollama loads a model on its first request, so a reachable server
        counts as ready."""
        try:
            models = self.list_models(timeout=timeout)
        except LLMUnavailable as e:
            return HealthStatus(False, False, str(e))
        except LLMResponseException as e:
            return HealthStatus(True, False, str(e))
        return HealthStatus(True, True, ", ".join(models[:5]))
