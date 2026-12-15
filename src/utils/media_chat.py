"""A conversation with the chat LLM about media files.

The window that shows it lives in ui.image.media_chat_window_qt; this module
holds what is sent: the turns, which media each user turn was sent with, and
how a round's messages are built from them.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from extensions.llm import ContentPart, LLMUnavailable, Message, strip_thinking_blocks
from extensions.llm.media import frame_parts, image_part, video_fits, video_part
from utils.audio_media import is_audio_for_display
from utils.translations import I18N

_ = I18N._

ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
# Shown in the history, never sent.
ROLE_NOTICE = "notice"

# Frames or pages sent for video, GIF and paged documents when the whole
# file cannot go as video.
MAX_CHAT_FRAMES = 8

# Instruction to the model, not shown to the user; English for the reason
# given for the LLM question prompt. The model is asked to answer in the
# user's language.
SYSTEM_PROMPT = (
    "You are looking at a media file together with the user. The image, frames "
    "or video they are talking about are attached to their messages. Answer "
    "their questions about it concisely, in the language they write in."
)


@dataclass
class ChatTurn:
    role: str
    text: str
    # User turns: the media the turn was sent with.
    media_path: Optional[str] = None
    # User turns: text added before the question in the request, not shown.
    context_text: str = ""
    # Assistant turns.
    reasoning: str = ""
    cancelled: bool = False
    stopped_early: bool = False
    # Notices: an error, or the announcement of a new media file.
    error: bool = False
    media_change: bool = False


@dataclass
class MediaAttachment:
    parts: List[ContentPart]
    # Number of frames or pages when the media went as images of several;
    # 0 for one image or a whole video.
    frame_count: int = 0
    as_video: bool = False


def media_attachment(media_path: str, client) -> MediaAttachment:
    """What is sent for *media_path*: the whole video when the backend reads
    video and the file is small enough, sampled frames or pages for other
    dynamic media, else one image (the first frame or page for formats that
    are not rasters). Raises LLMUnavailable for audio and unreadable media."""
    from image.frame_cache import FrameCache
    from utils.media_utils import is_classifier_dynamic_media_path, is_video_path_by_extension

    if is_audio_for_display(media_path):
        raise LLMUnavailable(_("Chatting about audio is not available"))
    max_dim = client.settings.image_max_dim
    try:
        if is_classifier_dynamic_media_path(media_path):
            if (client.backend.capabilities.video and is_video_path_by_extension(media_path)
                    and video_fits(media_path)):
                return MediaAttachment([video_part(media_path)], as_video=True)
            _planned, frames = FrameCache.stream_frame_samples(media_path, max_samples=MAX_CHAT_FRAMES)
            paths = []
            for path in frames:
                paths.append(path)
                if len(paths) >= MAX_CHAT_FRAMES:
                    break
            if hasattr(frames, "close"):
                frames.close()
            if len(paths) > 1:
                return MediaAttachment(frame_parts(paths, max_dim, source_path=media_path),
                                       frame_count=len(paths))
        from utils.pillow_plugins import ensure_pillow_plugins_registered
        ensure_pillow_plugins_registered()
        raster = FrameCache.get_image_path(media_path)
        return MediaAttachment([image_part(raster, max_dim, source_path=media_path)])
    except LLMUnavailable:
        raise
    except Exception as e:
        raise LLMUnavailable(_("Cannot read {0}: {1}").format(os.path.basename(media_path), e)) from e


def describe_media(media_path: str) -> str:
    """A short text about *media_path* for the model: file name, size in
    pixels and the generation prompt, where they can be read."""
    lines = [_("File name: {0}").format(os.path.basename(media_path))]
    try:
        from image.frame_cache import FrameCache
        from PIL import Image
        with Image.open(FrameCache.get_image_path(media_path)) as img:
            lines.append(_("Dimensions: {0}x{1}").format(*img.size))
    except Exception:
        pass
    try:
        from image.image_data_extractor import image_data_extractor
        positive, _negative = image_data_extractor.extract_prompts_all_strategies(media_path)
        if positive:
            lines.append(_("Generation prompt: {0}").format(positive))
    except Exception:
        pass
    return "\n".join(lines)


@dataclass
class MediaChatSession:
    system_prompt: str = SYSTEM_PROMPT
    turns: List[ChatTurn] = field(default_factory=list)
    # Sent with every request so a server can keep the conversation on one
    # slot and reuse its cache; new for every cleared conversation.
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    _attachments: Dict[str, MediaAttachment] = field(default_factory=dict, repr=False)

    def clear(self) -> None:
        self.turns.clear()
        self._attachments.clear()
        self.session_id = uuid.uuid4().hex

    def last_user_media(self) -> Optional[str]:
        for turn in reversed(self.turns):
            if turn.role == ROLE_USER:
                return turn.media_path
        return None

    def sent_media(self) -> List[str]:
        seen: List[str] = []
        for turn in self.turns:
            if turn.role == ROLE_USER and turn.media_path and turn.media_path not in seen:
                seen.append(turn.media_path)
        return seen

    def add_user_turn(self, text: str, media_path: str, context_text: str = "") -> ChatTurn:
        """Add a user turn sent with *media_path*. A notice goes before it
        when the media differs from the previous user turn's."""
        previous = self.last_user_media()
        if previous is not None and previous != media_path:
            notice = self.add_notice(_("New media: {0}").format(os.path.basename(media_path)))
            notice.media_change = True
        turn = ChatTurn(ROLE_USER, text, media_path=media_path, context_text=context_text)
        self.turns.append(turn)
        return turn

    def add_notice(self, text: str, error: bool = False) -> ChatTurn:
        turn = ChatTurn(ROLE_NOTICE, text, error=error)
        self.turns.append(turn)
        return turn

    def add_assistant_turn(self, text: str, reasoning: str = "", cancelled: bool = False,
                           stopped_early: bool = False) -> ChatTurn:
        turn = ChatTurn(ROLE_ASSISTANT, strip_thinking_blocks(text).strip(), reasoning=reasoning,
                        cancelled=cancelled, stopped_early=stopped_early)
        self.turns.append(turn)
        return turn

    def withdraw_last_user_turn(self) -> Optional[ChatTurn]:
        """Remove the last user turn and the notice before it, after a
        request for it failed, so it is not sent again."""
        for index in range(len(self.turns) - 1, -1, -1):
            if self.turns[index].role == ROLE_USER:
                turn = self.turns.pop(index)
                if index > 0 and self.turns[index - 1].media_change:
                    self.turns.pop(index - 1)
                if turn.media_path not in self.sent_media():
                    self._attachments.pop(turn.media_path, None)
                return turn
        return None

    def attachment_for(self, media_path: str, attach: Callable[[str], MediaAttachment]) -> MediaAttachment:
        if media_path not in self._attachments:
            self._attachments[media_path] = attach(media_path)
        return self._attachments[media_path]

    def build_messages(self, attach: Callable[[str], MediaAttachment]) -> List[Message]:
        """The request for the next round: the system prompt, then every user
        and assistant turn. A media file's attachment goes only with the
        first user turn sent with it; assistant turns carry their answer
        without reasoning, and notices are left out."""
        messages = [Message.system(self.system_prompt)]
        attached: set = set()
        for turn in self.turns:
            if turn.role == ROLE_USER:
                text = turn.text
                if turn.context_text:
                    text = turn.context_text + "\n\n" + text
                parts: List[ContentPart] = []
                if turn.media_path and turn.media_path not in attached:
                    attached.add(turn.media_path)
                    parts = self.attachment_for(turn.media_path, attach).parts
                messages.append(Message.user(text, *parts))
            elif turn.role == ROLE_ASSISTANT and turn.text:
                messages.append(Message.assistant(turn.text))
        return messages


def _blockquote(text: str) -> str:
    return "\n".join(f"> {line}" if line else ">" for line in text.strip().splitlines())


def conversation_markdown(session: MediaChatSession, include_reasoning: bool = False) -> str:
    """The conversation as Markdown: a heading per message, the media file
    under each user message that changes it, notices in italics, and with
    *include_reasoning* each answer's reasoning as a block quote before it.
    Message text is kept as written, since model answers are often
    Markdown already."""
    blocks: List[str] = []
    previous_media: Optional[str] = None
    for turn in session.turns:
        if turn.role == ROLE_USER:
            block = "## " + _("You")
            if turn.media_path and turn.media_path != previous_media:
                block += "\n\n*" + _("Media: {0}").format(os.path.basename(turn.media_path)) + "*"
                previous_media = turn.media_path
            blocks.append(block + "\n\n" + turn.text.strip())
        elif turn.role == ROLE_ASSISTANT:
            block = "## " + _("Assistant")
            if include_reasoning and turn.reasoning.strip():
                block += "\n\n" + _blockquote("**" + _("Thinking") + "**\n\n" + turn.reasoning.strip())
            if turn.text:
                block += "\n\n" + turn.text.strip()
            if turn.cancelled:
                block += "\n\n*" + _("[cancelled]") + "*"
            if turn.stopped_early:
                block += "\n\n*" + _("[stopped early: the answer started repeating or ran out of tokens]") + "*"
            blocks.append(block)
        elif turn.role == ROLE_NOTICE:
            if turn.media_change:
                continue  # the next user message names its media
            blocks.append("*" + turn.text.strip() + "*")
    return "\n\n".join(blocks) + ("\n" if blocks else "")
