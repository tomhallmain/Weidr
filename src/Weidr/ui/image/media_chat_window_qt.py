"""
Chat with the configured LLM about the media of an AppWindow.

One window per AppWindow (open_for / close_for). The media a message is
sent with is read when it is sent: the pinned file, or with "Follow Current
Media" the window's active media at that moment. Generation runs on a
worker thread that reports to the window through Qt signals only.
"""

from __future__ import annotations

import html
import os
import threading
from typing import Callable, Dict, Optional, Set, Tuple
from urllib.parse import urlsplit

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QTextBrowser,
    QToolButton, QVBoxLayout, QWidget,
)

from extensions.llm import (
    CancelToken,
    GenerationRequest,
    LLMGenerationCancelled,
    LLMResponseException,
    split_thinking,
)
from extensions.llm.client import PRIORITY_INTERACTIVE
from extensions.llm.settings import (
    BACKEND_ANTHROPIC,
    BACKEND_OLLAMA,
    BACKEND_OPENAI_COMPATIBLE,
    BACKEND_SYSTEMONE,
)
from extensions.llm.postprocess import streaming_visible_response
from lib.multi_display_qt import SmartDialog
from Weidr.ui.app_style import AppStyle
from Weidr.utils.audio_media import is_audio_for_display
from Weidr.utils.llm_config import PURPOSE_CHAT, get_llm_client
from Weidr.utils.llm_media import media_attachment
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.media_chat import (
    ROLE_ASSISTANT,
    ROLE_NOTICE,
    ROLE_USER,
    MediaChatSession,
    conversation_markdown,
    describe_media,
)
from Weidr.utils.translations import _

logger = get_logger("media_chat_window_qt")

THUMBNAIL_SIZE = 64
RENDER_INTERVAL_MS = 50
FOLLOW_POLL_MS = 1000


def provider_label(backend_name: str) -> str:
    """Display name of an LLM backend; unknown names are shown as they are."""
    labels = {
        BACKEND_OPENAI_COMPATIBLE: _("OpenAI-compatible server"),
        BACKEND_OLLAMA: "Ollama",
        BACKEND_ANTHROPIC: "Anthropic",
        BACKEND_SYSTEMONE: "systemone",
    }
    return labels.get(backend_name, backend_name)


def server_address(url: str) -> str:
    """host:port of *url*, without any credentials in it."""
    return urlsplit(url).netloc.rpartition("@")[2] or url


class _ChatBridge(QObject):
    chunk = Signal(int, str)
    finished = Signal(int, object)
    software = Signal(object, str)


class _ChatInput(QPlainTextEdit):
    """Enter sends; Shift+Enter inserts a line break."""

    submitted = Signal()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
            event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self.submitted.emit()
            return
        super().keyPressEvent(event)


class MediaChatWindow(SmartDialog):
    _windows: Dict[int, "MediaChatWindow"] = {}

    @classmethod
    def open_for(cls, app_window, app_actions, media_path: str) -> "MediaChatWindow":
        """Show *app_window*'s chat window, pinned to *media_path*; the
        window already open for it is brought forward and re-pinned."""
        window = cls._windows.get(id(app_window))
        if window is not None and window.is_alive():
            window.pin_media(media_path)
            window.refresh_llm_label()
        else:
            window = cls(app_window, app_actions, media_path)
            cls._windows[id(app_window)] = window
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    @classmethod
    def close_for(cls, app_window) -> None:
        window = cls._windows.pop(id(app_window), None)
        if window is not None and window.is_alive():
            window.close()

    def __init__(
        self,
        app_window: QWidget,
        app_actions,
        media_path: str,
        client_factory: Optional[Callable] = None,
    ) -> None:
        super().__init__(
            parent=app_window,
            position_parent=app_window,
            title=_("Media Chat"),
            geometry="620x720",
        )
        self._app_window_key = id(app_window)
        self._app_actions = app_actions
        self._client_factory = client_factory or (lambda: get_llm_client(PURPOSE_CHAT))
        self._session = MediaChatSession()
        self._pinned_path = media_path
        self._shown_path: Optional[str] = None
        self._has_closed = False
        # Each request gets a number; results of an abandoned request
        # (cleared conversation) are dropped when they arrive.
        self._generation = 0
        self._busy = False
        self._cancel = None
        self._partial = ""
        self._render_pending = False
        # (backend, server URL, model) of the last answer, shown while no
        # model is configured and the server picks one.
        self._server_model: Optional[tuple] = None
        # Server software by (backend, server URL), looked up on a worker
        # thread since it asks the server.
        self._software: Dict[Tuple[str, str], str] = {}
        self._software_pending: Set[Tuple[str, str]] = set()

        self._bridge = _ChatBridge(self)
        self._bridge.chunk.connect(self._on_chunk)
        self._bridge.finished.connect(self._on_finished)
        self._bridge.software.connect(self._on_software)

        self._build_ui()
        self._bind_shortcuts()
        self._follow_timer = QTimer(self)
        self._follow_timer.setInterval(FOLLOW_POLL_MS)
        self._follow_timer.timeout.connect(self._refresh_header)
        self._refresh_header()
        self.refresh_llm_label()
        self._render()

    # -- UI --------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        style = f"color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR};"

        header = QHBoxLayout()
        self._thumbnail = QLabel()
        self._thumbnail.setFixedSize(THUMBNAIL_SIZE, THUMBNAIL_SIZE)
        self._thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.addWidget(self._thumbnail)
        header_text = QVBoxLayout()
        self._media_label = QLabel()
        self._media_label.setWordWrap(True)
        self._media_label.setStyleSheet(style)
        header_text.addWidget(self._media_label)
        self._media_note = QLabel()
        self._media_note.setWordWrap(True)
        self._media_note.setStyleSheet(style)
        header_text.addWidget(self._media_note)
        self._llm_label = QLabel()
        self._llm_label.setWordWrap(True)
        self._llm_label.setStyleSheet(style)
        header_text.addWidget(self._llm_label)
        options = QHBoxLayout()
        self._follow_cb = QCheckBox(_("Follow Current Media"))
        self._follow_cb.setToolTip(_("Send each message with the media shown in the main window at that moment."))
        self._follow_cb.toggled.connect(self._on_follow_toggled)
        options.addWidget(self._follow_cb)
        self._metadata_cb = QCheckBox(_("Send Metadata"))
        self._metadata_cb.setToolTip(_("Add the file name, dimensions and generation prompt to the first message about a media file."))
        options.addWidget(self._metadata_cb)
        self._use_current_btn = QPushButton(_("Use Current Media"))
        self._use_current_btn.clicked.connect(self.use_current_media)
        options.addWidget(self._use_current_btn)
        options.addStretch()
        header_text.addLayout(options)
        header.addLayout(header_text, 1)
        layout.addLayout(header)

        self._history = QTextBrowser()
        self._history.setOpenExternalLinks(False)
        self._history.setStyleSheet(style)
        layout.addWidget(self._history, 1)

        self._thinking_btn = QToolButton()
        self._thinking_btn.setText(_("Thinking"))
        self._thinking_btn.setCheckable(True)
        self._thinking_btn.setChecked(False)
        self._thinking_btn.setArrowType(Qt.ArrowType.RightArrow)
        self._thinking_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._thinking_btn.toggled.connect(self._on_thinking_toggled)
        layout.addWidget(self._thinking_btn)
        self._thinking_view = QPlainTextEdit()
        self._thinking_view.setReadOnly(True)
        self._thinking_view.setMaximumHeight(140)
        self._thinking_view.setStyleSheet(style)
        self._thinking_view.setVisible(False)
        layout.addWidget(self._thinking_view)

        self._status = QLabel()
        self._status.setWordWrap(True)
        self._status.setStyleSheet(style)
        layout.addWidget(self._status)

        self._input = _ChatInput()
        self._input.setPlaceholderText(_("Ask about this media (Enter sends, Shift+Enter for a new line)"))
        self._input.setMaximumHeight(90)
        self._input.submitted.connect(self.send)
        layout.addWidget(self._input)

        buttons = QHBoxLayout()
        self._send_btn = QPushButton(_("Send"))
        self._send_btn.clicked.connect(self.send)
        buttons.addWidget(self._send_btn)
        self._stop_btn = QPushButton(_("Stop"))
        self._stop_btn.clicked.connect(self.stop)
        buttons.addWidget(self._stop_btn)
        self._new_btn = QPushButton(_("New"))
        self._new_btn.setToolTip(_("Clear the conversation"))
        self._new_btn.clicked.connect(self.new_chat)
        buttons.addWidget(self._new_btn)
        self._copy_btn = QPushButton(_("Copy Answer"))
        self._copy_btn.clicked.connect(self.copy_answer)
        buttons.addWidget(self._copy_btn)
        self._copy_all_btn = QPushButton(_("Copy Conversation"))
        self._copy_all_btn.setToolTip(_("Copy the whole conversation as Markdown"))
        self._copy_all_btn.clicked.connect(self.copy_conversation)
        buttons.addWidget(self._copy_all_btn)
        self._include_thinking_cb = QCheckBox(_("Include Thinking"))
        self._include_thinking_cb.setToolTip(_("Add each answer's reasoning to the copied conversation"))
        buttons.addWidget(self._include_thinking_cb)
        buttons.addStretch()
        layout.addLayout(buttons)

    def _bind_shortcuts(self) -> None:
        esc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        esc.activated.connect(self.close)

    # -- Media -----------------------------------------------------------------

    @property
    def has_closed(self) -> bool:
        return self._has_closed

    def is_alive(self) -> bool:
        """Open, and not deleted by Qt along with its parent."""
        import shiboken6
        return not self._has_closed and shiboken6.isValid(self)

    @property
    def session(self) -> MediaChatSession:
        return self._session

    def pin_media(self, media_path: str) -> None:
        self._pinned_path = media_path
        self._refresh_header()

    def use_current_media(self) -> None:
        path = self._active_media_path()
        if path:
            self.pin_media(path)

    def _active_media_path(self) -> Optional[str]:
        try:
            return self._app_actions.get_active_media_filepath()
        except Exception:
            return None

    def _media_for_send(self) -> Optional[str]:
        """The media the next message goes with, read now."""
        if self._follow_cb.isChecked():
            return self._active_media_path()
        return self._pinned_path

    def _on_follow_toggled(self, checked: bool) -> None:
        if checked:
            self._follow_timer.start()
        else:
            self._follow_timer.stop()
        self._refresh_header()

    def _refresh_header(self) -> None:
        path = self._media_for_send()
        missing = bool(path) and not os.path.exists(path)
        self._use_current_btn.setVisible(missing and not self._follow_cb.isChecked())
        if path != self._shown_path:
            self._shown_path = path
            self._media_label.setText(os.path.basename(path) if path else _("No media"))
            self._media_label.setToolTip(path or "")
            self._media_note.setText("")
            self._set_thumbnail(path if path and not missing else None)
        if missing:
            self._status.setText(_("The media file was moved or deleted. Use the current media to go on."))
        elif path and is_audio_for_display(path):
            self._status.setText(_("Chatting about audio is not available."))
        elif not self._busy:
            self._status.setText("")
        self._update_buttons()

    def _set_thumbnail(self, path: Optional[str]) -> None:
        self._thumbnail.clear()
        if not path or is_audio_for_display(path):
            return
        try:
            from Weidr.image.frame_cache import FrameCache
            pixmap = QPixmap(FrameCache.get_image_path(path))
        except Exception:
            return
        if not pixmap.isNull():
            self._thumbnail.setPixmap(pixmap.scaled(
                THUMBNAIL_SIZE, THUMBNAIL_SIZE,
                Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
            ))

    def _can_send_with(self, path: Optional[str]) -> bool:
        return bool(path) and os.path.exists(path) and not is_audio_for_display(path)

    def _update_buttons(self) -> None:
        self._send_btn.setEnabled(not self._busy and self._can_send_with(self._media_for_send()))
        self._stop_btn.setEnabled(self._busy)
        self._copy_btn.setEnabled(self._last_answer() is not None)
        self._copy_all_btn.setEnabled(bool(self._session.turns))

    def refresh_llm_label(self, answered_model: str = "") -> None:
        """Show the provider and model the next message goes to.
        *answered_model* is the model the last answer came from."""
        try:
            client = self._client_factory()
        except Exception as e:
            self._llm_label.setText(_("LLM unavailable: {0}").format(e))
            self._llm_label.setToolTip("")
            return
        backend = getattr(client.backend, "name", "") or client.settings.backend
        server = client.settings.resolved_base_url
        if answered_model:
            self._server_model = (backend, server, answered_model)
        model = client.settings.model
        if not model and self._server_model and self._server_model[:2] == (backend, server):
            model = self._server_model[2]
        key = (backend, server)
        if key not in self._software and key not in self._software_pending:
            self._software_pending.add(key)
            threading.Thread(target=self._look_up_software, args=(key, client), daemon=True).start()
        provider = self._software.get(key) or provider_label(backend)
        self._llm_label.setText(_("Provider: {0} · Model: {1}").format(
            f"{provider} ({server_address(server)})", model or _("server default"),
        ))
        self._llm_label.setToolTip(server)

    def _look_up_software(self, key: Tuple[str, str], client) -> None:
        """Worker thread: never touches widgets."""
        try:
            name = client.server_software()
        except Exception as e:
            logger.debug("Server software lookup failed: %s", e)
            name = ""
        self._emit(self._bridge.software, key, name)

    def _on_software(self, key: Tuple[str, str], name: str) -> None:
        self._software_pending.discard(key)
        self._software[key] = name
        if not self._has_closed:
            self.refresh_llm_label()

    # -- Sending -----------------------------------------------------------------

    def send(self) -> None:
        text = self._input.toPlainText().strip()
        if not text or self._busy:
            return
        self._refresh_header()
        path = self._media_for_send()
        if not self._can_send_with(path):
            return
        context = ""
        if self._metadata_cb.isChecked() and path not in self._session.sent_media():
            context = describe_media(path)
        self._session.add_user_turn(text, path, context_text=context)
        self._input.clear()
        self.refresh_llm_label()
        self._start_generation()

    def _start_generation(self) -> None:
        self._generation += 1
        generation = self._generation
        self._busy = True
        self._partial = ""
        self._cancel = CancelToken()
        self._thinking_view.setPlainText("")
        self._status.setText(_("Waiting for the model…"))
        snapshot = MediaChatSession(
            system_prompt=self._session.system_prompt,
            turns=list(self._session.turns),
            session_id=self._session.session_id,
            _attachments=dict(self._session._attachments),
        )
        thread = threading.Thread(
            target=self._generate, args=(generation, snapshot, self._cancel), daemon=True
        )
        thread.start()
        self._update_buttons()
        self._render()

    def _generate(self, generation: int, snapshot: MediaChatSession, cancel) -> None:
        """Worker thread: never touches widgets."""
        payload: dict = {}
        try:
            client = self._client_factory()
            messages = snapshot.build_messages(lambda path: media_attachment(path, client))
            payload["attachments"] = snapshot._attachments
            req = GenerationRequest(
                messages,
                stream=client.backend.capabilities.streaming,
                session_id=snapshot.session_id,
            )
            payload["result"] = client.generate(
                req,
                cancel=cancel,
                priority=PRIORITY_INTERACTIVE,
                on_chunk=lambda chunk: self._emit(self._bridge.chunk, generation, chunk.accumulated),
            )
        except LLMGenerationCancelled:
            payload["cancelled"] = True
        except LLMResponseException as e:
            payload["error"] = str(e)
        except Exception as e:
            logger.error(_("Media chat request failed: {0}").format(e))
            payload["error"] = str(e)
        self._emit(self._bridge.finished, generation, payload)

    @staticmethod
    def _emit(signal, *args) -> None:
        try:
            signal.emit(*args)
        except RuntimeError:
            pass  # the window was deleted while the request ran

    def _on_chunk(self, generation: int, accumulated: str) -> None:
        if generation != self._generation:
            return
        self._partial = accumulated
        if not self._render_pending:
            self._render_pending = True
            QTimer.singleShot(RENDER_INTERVAL_MS, self._render)

    def _on_finished(self, generation: int, payload: dict) -> None:
        if generation != self._generation:
            return
        self._busy = False
        self._cancel = None
        self._status.setText("")
        attachments = payload.get("attachments")
        if attachments:
            self._session._attachments.update(attachments)
            self._show_attachment_note()
        if payload.get("cancelled"):
            reasoning, answer = split_thinking(self._partial)
            self._session.add_assistant_turn(answer, reasoning=reasoning, cancelled=True)
        elif "error" in payload:
            turn = self._session.withdraw_last_user_turn()
            if turn is not None and not self._input.toPlainText().strip():
                self._input.setPlainText(turn.text)
            self._session.add_notice(_("The request failed: {0}").format(payload["error"]), error=True)
        else:
            result = payload["result"]
            self._session.add_assistant_turn(
                result.text, reasoning=result.reasoning, stopped_early=result.truncated,
            )
            self._thinking_view.setPlainText(result.reasoning)
            self.refresh_llm_label(result.model)
        self._partial = ""
        self._refresh_header()
        self._render()

    def _show_attachment_note(self) -> None:
        path = self._session.last_user_media()
        attachment = self._session._attachments.get(path) if path else None
        if attachment is None or path != self._shown_path:
            return
        if attachment.frame_count:
            self._media_note.setText(_("Sent as {0} frames or pages").format(attachment.frame_count))
        elif attachment.as_video:
            self._media_note.setText(_("Sent as video"))

    def stop(self) -> None:
        if self._cancel is not None:
            self._cancel.cancel()

    def new_chat(self) -> None:
        if self._busy:
            self.stop()
            self._generation += 1
            self._busy = False
            self._cancel = None
        self._partial = ""
        self._session.clear()
        self._thinking_view.setPlainText("")
        self._media_note.setText("")
        self._refresh_header()
        self._render()

    def _last_answer(self) -> Optional[str]:
        for turn in reversed(self._session.turns):
            if turn.role == ROLE_ASSISTANT and turn.text:
                return turn.text
        return None

    def copy_answer(self) -> None:
        answer = self._last_answer()
        if answer is None:
            return
        QGuiApplication.clipboard().setText(answer)
        if self._app_actions:
            self._app_actions.toast(_("Copied the answer"))

    def copy_conversation(self) -> None:
        if not self._session.turns:
            return
        text = conversation_markdown(self._session, self._include_thinking_cb.isChecked())
        QGuiApplication.clipboard().setText(text)
        if self._app_actions:
            self._app_actions.toast(_("Copied the conversation"))

    # -- Rendering ---------------------------------------------------------------

    def _on_thinking_toggled(self, checked: bool) -> None:
        self._thinking_btn.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self._thinking_view.setVisible(checked)

    @staticmethod
    def _paragraph(label: str, text: str, color: Optional[str] = None, italic: bool = False) -> str:
        body = html.escape(text).replace("\n", "<br>")
        if italic:
            body = f"<i>{body}</i>"
        style = f' style="color: {color};"' if color else ""
        head = f"<b>{html.escape(label)}</b><br>" if label else ""
        return f"<p{style}>{head}{body}</p>"

    def _render(self) -> None:
        self._render_pending = False
        if self._has_closed:
            return
        parts = []
        for turn in self._session.turns:
            if turn.role == ROLE_USER:
                parts.append(self._paragraph(_("You"), turn.text))
            elif turn.role == ROLE_ASSISTANT:
                text = turn.text
                if turn.cancelled:
                    text += "\n" + _("[cancelled]")
                if turn.stopped_early:
                    text += "\n" + _("[stopped early: the answer started repeating or ran out of tokens]")
                parts.append(self._paragraph(_("Assistant"), text))
            elif turn.role == ROLE_NOTICE:
                parts.append(self._paragraph("", turn.text, "#c07830" if turn.error else None, italic=True))
        if self._busy:
            visible = streaming_visible_response(self._partial)
            reasoning, _answer = split_thinking(self._partial)
            if reasoning:
                self._thinking_view.setPlainText(reasoning)
                if not visible:
                    self._status.setText(_("The model is thinking…"))
            if visible:
                self._status.setText("")
            parts.append(self._paragraph(_("Assistant"), visible or "…"))
        self._history.setHtml("".join(parts))
        bar = self._history.verticalScrollBar()
        bar.setValue(bar.maximum())
        self._update_buttons()

    # -- Lifecycle ---------------------------------------------------------------

    def closeEvent(self, event) -> None:
        self.stop()
        self._generation += 1
        self._has_closed = True
        self._follow_timer.stop()
        if MediaChatWindow._windows.get(self._app_window_key) is self:
            MediaChatWindow._windows.pop(self._app_window_key, None)
        super().closeEvent(event)
