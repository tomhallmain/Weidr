"""Model Context Protocol front end.

A front end for driving a running Weidr session -- browsing, marking,
deleting/hiding files, triggering a compare or a Teikr image-generation
request -- from an external agent.

This module is deliberately mode-agnostic: it knows nothing about Qt or
about the headless entry point. It calls through a *session* object handed
back by ``session_resolver``, a callable supplied by whichever entry point
constructs this class. ``ui/app_window/mcp_session_qt.py`` adapts a live
``AppWindow`` to that session shape for ``app_qt.py``; ``app_headless.py``
builds one directly from a Qt-free ``FileBrowser``/``CompareManager`` pair.
Either way the session already answers every call safely -- in the Qt case
because ``AppWindow.app_actions`` entries are already wrapped onto the GUI
thread, in the headless case because there is no GUI thread to marshal onto.
This module contains no thread-marshaling of its own.

The session is resolved fresh on every ``dispatch``/``read_resource`` call,
never cached. Weidr can have zero, one, or several windows open at once, and
which one is "current" changes over time -- capturing one at construction
time would go stale exactly the way ``MarkedFileMover._current_media`` does
when the dialog it belongs to is left open across other UI activity.

Everything except :meth:`MCPServerExtension._serve` is ordinary code and is
tested as such. ``_serve`` is the only part that touches the MCP SDK, kept
small deliberately -- see its docstring.

HTTP rather than stdio, which is MCP's usual default: under stdio the
*client* launches the server as a subprocess, and a subprocess has none of
the state every callback here depends on -- a Qt window or a headless
session that belongs to an already-running process the client did not start.

**Loopback only**, and ``refuses_to_start`` explains why. When remote access
is actually wanted there are three ways out, smallest first: a reverse proxy
that terminates authentication, which needs nothing here and is the usual
answer for an HTTP service that speaks one protocol; implementing
``TokenVerifier`` plus the minimum ``AuthSettings`` the SDK insists on; or
leaving remote access out of scope. The proxy is the recommendation. This
becomes pressing the moment a headless process listens on anything but
localhost, since a machine with no display implies no trusted desktop
around it.
"""

from typing import Any, Callable, Optional

from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

logger = get_logger("mcp_server")


class MCPToolError(Exception):
    """A request that cannot be honoured, reported to the client as-is."""


# Tool -> the ProtectedActions values the GUI asks a password for on the
# same route: the @require_password on the controller method, or on opening
# the window the feature lives in (run_pipeline: the Pipelines tab's window,
# reached via open_prevalidations_window). A gated tool is refused while any
# of these is protected and a password is set. Nothing prompts over MCP;
# removing the password lifts the refusal.
PASSWORD_GATES = {
    "delete_file": ("delete_media",),
    "move_marks": ("run_file_actions",),
    "run_compare": ("run_compares",),
    "run_search": ("run_search", "run_compares"),
    "run_image_generation": ("run_image_generation",),
    "set_prevalidations_running": ("run_prevalidations",),
    "run_pipeline": ("edit_prevalidations",),
    "stop_pipeline": ("edit_prevalidations",),
    "resume_pipeline": ("edit_prevalidations",),
}


def tool_descriptors() -> list:
    """The tool surface, as plain data.

    Deliberately not the SDK's decorators: expressed this way the surface can
    be asserted without the SDK installed, and ``_serve`` becomes a loop over
    it rather than a second place the tools are defined.

    Names and descriptions only. A tool's *parameters* come from its
    handler's annotations in ``_register_tools``, which is what the SDK
    reads, so restating them here would be a second answer that could
    disagree.

    The names and descriptions are protocol payload, not UI text, and are
    deliberately not translated. A tool surface that changed shape with the
    user's interface language would describe different tools to a client
    depending on a setting the client cannot see, and the names have to stay
    fixed regardless -- they are what a client calls.
    """
    return [
        {
            "name": "get_current_file",
            "description": "The path of the file currently on screen (or held by a headless session), or null if none.",
        },
        {
            "name": "go_to_file",
            "description": (
                "Navigate to a file by name or path. Searches the current session first, "
                "opens it directly if it's a valid path on disk. A file vetoed by a "
                "prevalidation rule or the hidden list isn't shown: path stays the "
                "current file. A file that exists but is hidden by the window's file "
                "filter isn't navigated to: the result has found false, filtered_out "
                "true and the filter text."
            ),
        },
        {
            "name": "go_to_index",
            "description": (
                "Navigate to a file by its 1-based position in the current browse "
                "listing. A vetoed file isn't shown, as for go_to_file."
            ),
        },
        {
            "name": "next_file",
            "description": "Advance to the next file in the current browse listing.",
        },
        {
            "name": "previous_file",
            "description": "Go back to the previous file in the current browse listing.",
        },
        {
            "name": "get_index",
            "description": (
                "The current file's 1-based position in the browse listing (null if "
                "it isn't in the listing) and the listing's length. go_to_index with "
                "1 or with that length jumps to the first or last file."
            ),
        },
        {
            "name": "set_base_dir",
            "description": "Change the directory the current session is browsing.",
        },
        {
            "name": "open_file_list",
            "description": (
                "Browse a file list (CSV/TSV with a header row, or a JSON list of paths) in "
                "place of the directory, in the session's own window, as the File List "
                "dialog's Apply does; each listed file keeps its row as its record. "
                "path_column, filter_column/filter_value (only rows with that value), "
                "sort_column and descending default to the settings remembered for the "
                "list file and header, else the path column guessed from the rows, no "
                "filter and list order; the settings used are remembered. Returns the "
                "load summary: rows, files, missing and unsupported paths (counts, at "
                "most 500 paths each), duplicates, empty rows, columns, path column, "
                "filter and sort. Refused, with the reason, when the list can't be read, "
                "a named column doesn't exist or no listed file exists."
            ),
        },
        {
            "name": "close_file_list",
            "description": (
                "Leave the file list opened by open_file_list or the File List dialog and "
                "browse the session's directory again, at the file current before the "
                "list opened. Refused when no such list is open or there is no "
                "directory to return to. Returns what is browsed now, as get_file_list."
            ),
        },
        {
            "name": "get_file_record",
            "description": (
                "The record (row) of a file in the open file list: list_path, "
                "path_column, path, record ({column: value} in list order, without the "
                "path column) and moved_from when the file was renamed while the list was "
                "open. path defaults to the current file. record is null without an "
                "open list or when the file has no row."
            ),
        },
        {
            "name": "get_file_list",
            "description": (
                "What the session is browsing: kind (directory, file_list or "
                "configured_list), base_dir, file_count, and for a file list its path, "
                "columns, path column, filter, sort and whether close_file_list can "
                "leave it."
            ),
        },
        {
            "name": "export_file_list",
            "description": (
                "Write the files of the open file list as browsed now (order, filter and "
                "moves applied) to the CSV out_path: a current_path column, then the "
                "list's columns from each file's record. Returns the row count."
            ),
        },
        {
            "name": "hide_current_file",
            "description": "Hide a file from the current listing without deleting it. Defaults to the current file.",
        },
        {
            "name": "delete_file",
            "description": "Delete a file from disk (honouring the configured trash folder, if any).",
        },
        {
            "name": "list_marks",
            "description": "The current mark list. Marks are shared process-wide, not per-session.",
        },
        {
            "name": "toggle_mark",
            "description": (
                "Mark a file if it isn't marked, unmark it if it is. Defaults to the "
                "current file. Marks are shared process-wide, not per-session."
            ),
        },
        {
            "name": "go_to_mark",
            "description": (
                "Navigate to the next marked file (or the previous one, if backward "
                "is set), wrapping around at the end of the mark list."
            ),
        },
        {
            "name": "clear_marks",
            "description": "Empty the mark list. Marks are shared process-wide, not per-session.",
        },
        {
            "name": "add_marks_series",
            "description": (
                "Mark every file between the last existing mark and the current file, "
                "in file-listing order. Needs at least one existing mark to start from."
            ),
        },
        {
            "name": "move_marks",
            "description": (
                "Move (or copy) every marked file into target_dir. Successfully "
                "transferred files are removed from the mark list; files that failed "
                "or already existed at the target stay marked. Moved files leave the "
                "open file list."
            ),
        },
        {
            "name": "convert_to_jpg",
            "description": (
                "Convert every convertible image in the current directory scope to JPG. "
                "overwrite_existing=True also re-encodes files already JPG (stripping "
                "EXIF) and overwrites existing .jpg targets; False converts only "
                "non-JPG sources and leaves existing targets alone."
            ),
        },
        {
            "name": "convert_svg_to_png",
            "description": (
                "Rasterise every SVG in the current directory scope to a PNG beside it. "
                "overwrite_existing controls whether an existing .png target is replaced."
            ),
        },
        {
            "name": "scale_images",
            "description": (
                "Scale every image in the current directory scope so its pixel count "
                "matches target_side squared (aspect ratio preserved). Modifies files "
                "in place."
            ),
        },
        {
            "name": "strip_video_metadata",
            "description": (
                "Write a metadata-stripped sibling copy of every video in the current "
                "directory scope (container tags and chapters removed, stream copy)."
            ),
        },
        {
            "name": "run_compare",
            "description": (
                "Start a GROUP-mode compare/grouping run (results land in "
                "compare_results' file_groups). With mode, the setup is switched to that "
                "compare mode (in an app window, the window's compare mode); refused "
                "while the setup is composite (several instances, see "
                "set_compare_settings). Without mode, the configured setup runs as it "
                "stands, composite included; a composite setup whose instances have "
                "search texts runs only through run_search. run_mode=GROUP_COMPLEMENT (not with "
                "find_duplicates) then switches to the scanned files no group contains, "
                "in browse-listing order, in compare_results' files_matched; if every "
                "file was grouped, compare_results' run_mode stays GROUP. Returns once "
                "the run is started, not once it has finished -- poll the "
                "compare_status resource or call health_check to find out when it's done."
            ),
        },
        {
            "name": "run_search",
            "description": (
                "Start a SEARCH-mode compare run for the given search_text and/or "
                "search_media_path (positive) and search_text_negative and/or "
                "negative_search_media_path (negative) -- at least one is required. "
                "mode is applied, or left out, as for run_compare. In a composite "
                "setup, an instance's own search texts replace these for that "
                "instance; instances without one use these. "
                "Results land in compare_results' files_matched. Returns once the run "
                "is started, not once it has finished -- poll compare_status or call "
                "health_check to find out when it's done."
            ),
        },
        {
            "name": "set_compare_settings",
            "description": (
                "Change the compare settings later run_compare/run_search runs use -- the "
                "compare settings window's settings, instances and data filter. `settings` is "
                "an object with any of: instances (list of 1-10 objects {compare_mode, "
                "enabled, threshold (null = the global threshold on the primary mode, "
                "else the instance mode's default), weight, search_text, "
                "search_text_negative (embedding modes only)}; replaces all instances, "
                "the first one's mode becomes the compare mode, several make the setup "
                "composite), combination_logic (AND, OR or WEIGHTED; how a composite "
                "setup combines instance results; WEIGHTED uses the weights), "
                "threshold (number, null = the compare mode's default; on that mode's "
                "scale -- e.g. a 0-1 similarity for embedding modes, a LAB distance for "
                "COLOR_MATCHING -- and applied only while that mode is the compare mode, "
                "other modes use their default), threshold_mode (only with threshold: the "
                "compare mode name it is for; default the compare mode after any "
                "instances change, so set it to prepare a run_compare/run_search that "
                "switches modes), counter_limit (whole number >= 1, null = config default), "
                "overwrite, store_checkpoints, use_matrix_comparison, "
                "search_only_return_closest (true/false), group_sort (ASC or DESC), "
                "data_filter (null to clear, or a filter object). Absent keys stay as "
                "they are. A filter object is one of {type: size, min_size/max_size/"
                "exact_size: [w, h], size_tolerance}, {type: model, models: [names], "
                "mode: include|exclude, match_any, include_loras}, {type: classifier, "
                "classifier_name, domain: image|audio, selection_mode: "
                "selected_categories|model_strategy, categories: [names], mode: "
                "include|exclude, min_confidence, sample_ratio, positive_ratio (0-1; "
                "video/GIF/PDF frame sampling)}, or {type: group, operator: and|or|not, "
                "filters: [filter objects]}; the classifiers resource lists models and "
                "categories. Everything is validated before anything changes. Refused "
                "while a compare is running. Returns the resulting settings, as the "
                "compare_settings resource reports them."
            ),
        },
        {
            "name": "run_image_generation",
            "description": (
                "Ask Teikr to generate from the current file. Returns once the "
                "request is queued, not once it has finished."
            ),
        },
        {
            "name": "extract_peek_frames",
            "description": (
                "Run PEEK frame detection on the current (or given) video/GIF file and "
                "write its most essential frames as PNGs (each tagged related_image back "
                "at the source file). Requires the optional peek dependency; requires "
                "media_path (or the current file) to be a video or GIF under the "
                "configured duration limit."
            ),
        },
        {
            "name": "extract_peek_frames_batch",
            "description": (
                "Run PEEK frame detection over every video/GIF in the current directory "
                "scope, writing each file's most essential frames as PNGs (each tagged "
                "related_image back at its source). Requires the optional peek dependency."
            ),
        },
        {
            "name": "extract_frames",
            "description": (
                "Write frames of the current (or given) video/GIF as PNGs, each tagged "
                "related_image back at the source. With no strategy, every enabled "
                "strategy runs in one pass, which is the normal call. Naming one runs "
                "only it: 'first' and 'last' take the ends and need no model, 'peek' "
                "scores candidates with the optional peek model (k, fps), 'trigger' "
                "takes the frame a classifier action or prevalidation fires on "
                "(action_name, kind, start_slot, sample_ratio). A frame two strategies "
                "both pick is written once; the count comes back as duplicates_skipped, "
                "and a strategy that could not run is named in errors."
            ),
        },
        {
            "name": "extract_frames_batch",
            "description": (
                "Run extract_frames over every video/GIF in the current directory "
                "scope, returning per-run counts. One file failing does not stop the "
                "rest."
            ),
        },
        {
            "name": "find_trigger",
            "description": (
                "Scan a file (default: the current one) for the first sample a classifier "
                "action or prevalidation (kind) triggers on, and report it; nothing is "
                "moved or played. Video/GIF/PDF/ePub results give slot_index and a position "
                "(ms or 0-based page); pass start_slot=slot_index+1 for the next trigger "
                "(wrapped=true when the scan looped back). A still is one sample, and its "
                "detail carries the classifier's ranked predictions even when it doesn't "
                "match. sample_ratio (0-1] samples more densely. Can be slow: it runs the "
                "action's models over each sample."
            ),
        },
        {
            "name": "list_trigger_actions",
            "description": (
                "The classifier actions and prevalidations find_trigger can use, by kind, "
                "with the media types each applies to (null for all)."
            ),
        },
        {
            "name": "ask_llm_question",
            "description": (
                "Ask the configured classification LLM a yes/no question about a file "
                "(default: the current one), as a classifier rule's LLM question does: "
                "the file goes as a whole (one image, a whole video where the server "
                "reads video, else up to 8 frames or pages in one request). answer is "
                "yes, no, or null with unclear=true (the reply was neither; refused=true "
                "too when the model declined) or with "
                "error set (no answer: LLM switched off, server unreachable). A refusal "
                "or unclear reply is asked again as configured (llm_refusal_retries); "
                "attempts counts the requests, model names the one that answered. Audio "
                "files go to the audio service when it is configured, with the start "
                "of the soundtrack. confidence is the answer's probability where the "
                "server reports one (logprobs, or the audio service). Yes and no answers are cached per file version, question and model; "
                "use_cache=false asks again. Nothing is moved or marked."
            ),
        },
        {
            "name": "ask_llm_about_media",
            "description": (
                "Send a free-text prompt with a file (default: the current one) to the "
                "configured chat LLM and return its answer: one round of the media chat, "
                "with no earlier turns, so repeat any context the prompt needs. The file "
                "goes as for ask_llm_question; sent_as says how (image, frames with "
                "frame_count, or video). include_metadata adds the file name, pixel size "
                "and generation prompt; include_reasoning returns a reasoning model's "
                "thinking. error is set when there was no answer."
            ),
        },
        {
            "name": "set_prevalidations_running",
            "description": (
                "Turn prevalidation rules on or off while browsing the current directory, "
                "as the app's toggle does (saved per directory)."
            ),
        },
        {
            "name": "run_pipeline",
            "description": (
                "Run a classifier pipeline over every file in a directory profile's "
                "directories, then its file lists, as the Pipelines tab's Run on Profile "
                "does. profile_name defaults to the profile selected in that tab. To run "
                "over a file list (CSV/TSV/JSON) instead, give list_path (optionally "
                "path_column, filter_column and filter_value; files run in list order), or "
                "open_list=true for the list the session is browsing, in its browsing order; "
                "either excludes profile_name. A list run's column conditions read each "
                "file's row. Returns once started, with "
                "the run_id and warnings that include earlier runs on the same or "
                "overlapping directories; read the pipeline_status resource for progress "
                "and the final stats. Refused while any pipeline run (from the app or "
                "here) is running on overlapping directories. A pipeline "
                "with GENERATE actions is refused while Teikr is unreachable unless "
                "continue_without_teikr is true. See the pipelines and "
                "directory_profiles resources for names."
            ),
        },
        {
            "name": "stop_pipeline",
            "description": (
                "Stop a running pipeline run after its current file. run_id defaults to "
                "the run started by run_pipeline/resume_pipeline, else the only active "
                "run. Files already processed keep their actions; the run is recorded as "
                "cancelled and resume_pipeline can continue it."
            ),
        },
        {
            "name": "resume_pipeline",
            "description": (
                "Continue an unfinished (cancelled, failed or interrupted) pipeline run "
                "over the directories and file lists it recorded, skipping files it already "
                "processed. A run over a file list continues over the list read again (the "
                "session's open list when it is that list) and is refused when the list "
                "changed by more than the files the run already processed. "
                "run_id defaults to the newest resumable run (see the pipeline_history "
                "resource). Refused if the pipeline was edited since that run. "
                "continue_without_teikr works as for run_pipeline."
            ),
        },
        {
            "name": "health_check",
            "description": "Whether a session is available to drive, and whether a compare is currently running.",
        },
    ]


def resource_descriptors() -> list:
    """The read-only surface, as plain data.

    Resources answer rather than act, which is the whole distinction from
    tools: a client reads these to find out what it is driving before it
    asks for anything. Expressed the same way as ``tool_descriptors`` so
    both can be asserted without the SDK installed.

    The URIs are the client's address for each one and are protocol payload,
    so they are fixed and untranslated for the same reason the tool names
    are.
    """
    return [
        {
            "name": "current_file",
            "uri": "weidr://media/current",
            "description": "The path of the file currently on screen, or null if none.",
        },
        {
            "name": "marks",
            "uri": "weidr://marks",
            "description": "The current mark list.",
        },
        {
            "name": "compare_status",
            "uri": "weidr://compare/status",
            "description": (
                "Whether a compare is running, the active compare mode, and whether "
                "prevalidation rules run while browsing this directory."
            ),
        },
        {
            "name": "compare_settings",
            "uri": "weidr://compare/settings",
            "description": (
                "The compare settings set_compare_settings changes, in the same keys: "
                "instances and combination_logic, threshold with the threshold_mode it "
                "applies to and counter_limit (null = default) with the "
                "effective_threshold/effective_counter_limit a run uses, the run flags, "
                "group_sort and the data_filter; plus the resulting compare_mode and "
                "whether the setup is composite."
            ),
        },
        {
            "name": "classifiers",
            "uri": "weidr://classifiers",
            "description": (
                "Registered image and audio classifier models a classifier data_filter "
                "can name, with their categories and the categories model_strategy "
                "selects (empty if the model has no positive groups)."
            ),
        },
        {
            "name": "compare_results",
            "uri": "weidr://compare/results",
            "description": (
                "What the last (or currently running) compare found: file_groups "
                "for a GROUP-mode run, files_matched for a SEARCH-mode run (the "
                "matches) or a GROUP_COMPLEMENT run (the ungrouped files). run_mode "
                "names which of those the session is in. Empty if no compare has run yet."
            ),
        },
        {
            "name": "pipelines",
            "uri": "weidr://pipelines",
            "description": (
                "Classifier pipelines run_pipeline can run: name, whether active, kind "
                "(action or prevalidation) and the profile each last ran on, plus the "
                "profile selected in the Pipelines tab."
            ),
        },
        {
            "name": "directory_profiles",
            "uri": "weidr://profiles",
            "description": "Directory profiles run_pipeline can target, with their directories.",
        },
        {
            "name": "pipeline_status",
            "uri": "weidr://pipelines/status",
            "description": (
                "The latest run_pipeline/resume_pipeline run: whether it's still running, "
                "its run_id, pipeline, profile and directories, live progress, and once "
                "finished its stats and summary, or error. A finished run that was not "
                "interrupted also has post_mortem: the stem-group post-mortem's bucket index "
                "and the path of the run dump holding the full post-mortem."
            ),
        },
        {
            "name": "pipeline_history",
            "uri": "weidr://pipelines/history",
            "description": (
                "Recorded pipeline runs, newest first, from the app and MCP: status "
                "(running, completed, completed_with_errors, cancelled, failed, "
                "interrupted), timing, progress, the directories each ran on at the time, "
                "and whether it can be resumed."
            ),
        },
    ]


class MCPServerExtension:
    """Serves the MCP tool surface over HTTP, on its own thread.

    Takes a ``session_resolver`` rather than a fixed session so it can be
    constructed once and still see whichever session is "current" at each
    call -- see the module docstring on why that matters here.
    """

    def __init__(
        self,
        session_resolver: Callable[[], Optional[Any]],
        host: str = None,
        port: int = None,
        token: str = None,
    ):
        # Resolved at call time rather than from the module-level binding:
        # tests swap in a fresh Config per test, and only a fresh attribute
        # lookup sees the swap.
        from Weidr.utils.config import config as _config

        self._session_resolver = session_resolver
        self._host = host if host is not None else getattr(_config, "mcp_server_host", "localhost")
        self._port = port if port is not None else getattr(_config, "mcp_server_port", 0)
        self._token = token if token is not None else getattr(_config, "mcp_server_token", "")
        self._running = False
        self._server = None

    # ------------------------------------------------------------------
    # Authorisation
    # ------------------------------------------------------------------
    @staticmethod
    def _is_loopback(host: str) -> bool:
        return str(host or "").strip().lower() in ("", "localhost", "127.0.0.1", "::1")

    def refuses_to_start(self) -> "str | None":
        """Why this must not listen, or None when it may.

        Loopback only, for now. The SDK's own answer for authenticating a
        remote client is an OAuth resource server -- a ``token_verifier`` is
        rejected unless full ``AuthSettings`` with an issuer URL come with it
        -- which is more than a shared secret.

        Until that is built, a configured token is refused rather than
        ignored. Serving while a token sits unenforced would leave someone
        believing they are protected, which is worse than not serving.
        """
        if not self._port:
            return "no mcp_server_port configured"
        if not self._is_loopback(self._host):
            return (
                f"refusing to serve MCP on {self._host}: only a loopback bind is "
                "supported until authentication is implemented"
            )
        if self._token:
            return (
                "mcp_server_token is set but cannot be enforced yet; clear it to "
                "serve on loopback, where the port is reachable only as this user"
            )
        return None

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------
    def _resolve_session(self) -> Any:
        session = self._session_resolver()
        if session is None:
            raise MCPToolError("no session available")
        return session

    def dispatch(self, tool_name: str, arguments: dict = None) -> dict:
        """Run one tool call and return what the client should see."""
        arguments = arguments or {}
        session = self._resolve_session()

        gates = PASSWORD_GATES.get(tool_name)
        if gates:
            blocked = session.password_blocked(gates)
            if blocked is not None:
                raise MCPToolError(
                    f"{tool_name} needs the '{blocked}' password, which can't be entered over "
                    "MCP; it's refused while a password is set"
                )

        if tool_name == "get_current_file":
            return {"path": session.get_current_file()}
        if tool_name == "go_to_file":
            path = arguments.get("path")
            if not path:
                raise MCPToolError("go_to_file needs a path")
            hiding_filter = session.file_filter_hiding(str(path))
            if hiding_filter is not None:
                # Navigation is left alone: the file exists, but only clearing
                # the filter (a user decision) would list it.
                return {"found": False, "path": None, "filtered_out": True, "filter": hiding_filter}
            found_path = session.go_to_file(str(path))
            return {"found": found_path is not None, "path": found_path}
        if tool_name == "go_to_index":
            index = arguments.get("index")
            if index is None:
                raise MCPToolError("go_to_index needs an index")
            try:
                found_path = session.go_to_index(int(index))
            except ValueError as e:
                raise MCPToolError(str(e))
            return {"found": found_path is not None, "path": found_path}
        if tool_name == "next_file":
            new_path = session.next_file()
            return {"advanced": new_path is not None, "path": new_path}
        if tool_name == "previous_file":
            new_path = session.previous_file()
            return {"moved": new_path is not None, "path": new_path}
        if tool_name == "get_index":
            index, count = session.get_index()
            return {"index": index, "count": count}
        if tool_name == "set_base_dir":
            path = arguments.get("path")
            if not path:
                raise MCPToolError("set_base_dir needs a path")
            session.set_base_dir(str(path))
            return {"base_dir": session.get_base_dir()}
        if tool_name == "open_file_list":
            list_path = arguments.get("list_path")
            if not list_path:
                raise MCPToolError("open_file_list needs a list_path")
            descending = arguments.get("descending")
            try:
                return session.open_file_list(
                    str(list_path),
                    path_column=arguments.get("path_column") or None,
                    filter_column=arguments.get("filter_column") or None,
                    filter_value=(str(arguments["filter_value"])
                                  if arguments.get("filter_value") is not None else None),
                    sort_column=arguments.get("sort_column") or None,
                    descending=bool(descending) if descending is not None else None,
                )
            except ValueError as e:
                raise MCPToolError(str(e))
        if tool_name == "close_file_list":
            try:
                return session.close_file_list()
            except ValueError as e:
                raise MCPToolError(str(e))
        if tool_name == "get_file_record":
            return {"record": session.get_file_record(arguments.get("path") or None)}
        if tool_name == "get_file_list":
            return session.get_file_list()
        if tool_name == "export_file_list":
            out_path = arguments.get("out_path")
            if not out_path:
                raise MCPToolError("export_file_list needs an out_path")
            try:
                return session.export_file_list(str(out_path))
            except ValueError as e:
                raise MCPToolError(str(e))
        if tool_name == "hide_current_file":
            session.hide_current_file(arguments.get("path"))
            return {}
        if tool_name == "delete_file":
            path = arguments.get("path")
            if not path:
                raise MCPToolError("delete_file needs a path")
            session.delete_file(str(path))
            return {}
        if tool_name == "list_marks":
            return {"marks": list(session.list_marks())}
        if tool_name == "toggle_mark":
            try:
                marked, path = session.toggle_mark(arguments.get("path"))
            except ValueError as e:
                raise MCPToolError(str(e))
            return {"marked": marked, "path": path, "marks": list(session.list_marks())}
        if tool_name == "go_to_mark":
            try:
                path = session.go_to_mark(bool(arguments.get("backward", False)))
            except ValueError as e:
                raise MCPToolError(str(e))
            return {"path": path}
        if tool_name == "clear_marks":
            try:
                cleared = session.clear_marks()
            except ValueError as e:
                raise MCPToolError(str(e))
            return {"cleared": cleared, "marks": list(session.list_marks())}
        if tool_name == "add_marks_series":
            try:
                return session.add_marks_series()
            except ValueError as e:
                raise MCPToolError(str(e))
        if tool_name == "move_marks":
            target_dir = arguments.get("target_dir")
            if not target_dir:
                raise MCPToolError("move_marks needs a target_dir")
            try:
                return session.move_marks(str(target_dir), bool(arguments.get("copy", False)))
            except ValueError as e:
                raise MCPToolError(str(e))
        if tool_name == "convert_to_jpg":
            return session.convert_to_jpg(bool(arguments.get("overwrite_existing", False)))
        if tool_name == "convert_svg_to_png":
            return session.convert_svg_to_png(bool(arguments.get("overwrite_existing", False)))
        if tool_name == "scale_images":
            return session.scale_images(int(arguments.get("target_side", 320)))
        if tool_name == "strip_video_metadata":
            return session.strip_video_metadata()
        if tool_name == "run_compare":
            mode = arguments.get("mode")
            try:
                session.run_compare(
                    str(mode) if mode else None, bool(arguments.get("find_duplicates", False)),
                    run_mode=str(arguments.get("run_mode") or "GROUP"),
                )
            except ValueError as e:
                raise MCPToolError(str(e))
            return {"status": "started"}
        if tool_name == "run_search":
            mode = arguments.get("mode")
            try:
                session.run_search(
                    str(mode) if mode else None,
                    search_text=arguments.get("search_text"),
                    search_text_negative=arguments.get("search_text_negative"),
                    search_media_path=arguments.get("search_media_path"),
                    negative_search_media_path=arguments.get("negative_search_media_path"),
                )
            except ValueError as e:
                raise MCPToolError(str(e))
            return {"status": "started"}
        if tool_name == "set_compare_settings":
            try:
                return session.set_compare_settings(arguments.get("settings"))
            except ValueError as e:
                raise MCPToolError(str(e))
        if tool_name == "run_image_generation":
            session.run_image_generation(
                arguments.get("edit_suffix"), arguments.get("target_dir"),
            )
            return {"status": "started"}
        if tool_name == "extract_peek_frames":
            try:
                return session.extract_peek_frames(
                    media_path=arguments.get("media_path"),
                    k=arguments.get("k"),
                    fps=arguments.get("fps"),
                    target_dir=arguments.get("target_dir"),
                )
            except ValueError as e:
                raise MCPToolError(str(e))
        if tool_name == "extract_peek_frames_batch":
            return session.extract_peek_frames_batch(
                k=arguments.get("k"),
                fps=arguments.get("fps"),
                target_dir=arguments.get("target_dir"),
            )
        if tool_name in ("extract_frames", "extract_frames_batch"):
            sample_ratio = arguments.get("sample_ratio")
            strategy = arguments.get("strategy")
            shared = {
                # No strategy means every enabled one, in a single pass.
                "strategy": str(strategy) if strategy else None,
                "k": arguments.get("k"),
                "fps": arguments.get("fps"),
                "target_dir": arguments.get("target_dir"),
                "action_name": arguments.get("action_name"),
                "kind": str(arguments.get("kind")) if arguments.get("kind") else None,
                "start_slot": int(arguments.get("start_slot") or 0),
                "sample_ratio": float(sample_ratio) if sample_ratio is not None else None,
            }
            try:
                if tool_name == "extract_frames_batch":
                    return session.extract_frames_batch(**shared)
                return session.extract_frames(
                    media_path=arguments.get("media_path"), **shared,
                )
            except ValueError as e:
                raise MCPToolError(str(e))
        if tool_name == "find_trigger":
            action_name = arguments.get("action_name")
            if not action_name:
                raise MCPToolError("find_trigger needs an action_name")
            sample_ratio = arguments.get("sample_ratio")
            try:
                return session.find_trigger(
                    str(action_name),
                    kind=str(arguments.get("kind") or "classifier_action"),
                    media_path=arguments.get("media_path"),
                    start_slot=int(arguments.get("start_slot") or 0),
                    sample_ratio=float(sample_ratio) if sample_ratio is not None else None,
                )
            except ValueError as e:
                raise MCPToolError(str(e))
        if tool_name == "list_trigger_actions":
            return session.list_trigger_actions()
        if tool_name in ("ask_llm_question", "ask_llm_about_media"):
            text_key = "question" if tool_name == "ask_llm_question" else "prompt"
            text = arguments.get(text_key)
            if not text or not str(text).strip():
                raise MCPToolError(f"{tool_name} needs a {text_key}")
            shared = {"media_path": arguments.get("media_path") or None,
                      "model": arguments.get("model") or None}
            try:
                if tool_name == "ask_llm_question":
                    return session.ask_llm_question(
                        str(text), use_cache=bool(arguments.get("use_cache", True)), **shared)
                return session.ask_llm_about_media(
                    str(text),
                    include_metadata=bool(arguments.get("include_metadata", False)),
                    include_reasoning=bool(arguments.get("include_reasoning", False)),
                    **shared,
                )
            except ValueError as e:
                raise MCPToolError(str(e))
        if tool_name == "set_prevalidations_running":
            enabled = arguments.get("enabled")
            if enabled is None:
                raise MCPToolError("set_prevalidations_running needs enabled")
            session.set_prevalidations_running(bool(enabled))
            return {"prevalidations_running": session.get_prevalidations_running()}
        if tool_name == "run_pipeline":
            pipeline_name = arguments.get("pipeline_name")
            if not pipeline_name:
                raise MCPToolError("run_pipeline needs a pipeline_name")
            # Passed only when given, so a session without list support
            # still serves profile runs.
            list_kwargs = {
                key: str(arguments[key])
                for key in ("list_path", "path_column", "filter_column", "filter_value")
                if arguments.get(key)
            }
            if arguments.get("open_list"):
                list_kwargs["open_list"] = True
            try:
                return session.run_pipeline(
                    str(pipeline_name),
                    profile_name=arguments.get("profile_name") or None,
                    continue_without_teikr=bool(arguments.get("continue_without_teikr", False)),
                    **list_kwargs,
                )
            except ValueError as e:
                raise MCPToolError(str(e))
        if tool_name == "stop_pipeline":
            try:
                return session.stop_pipeline(arguments.get("run_id") or None)
            except ValueError as e:
                raise MCPToolError(str(e))
        if tool_name == "resume_pipeline":
            try:
                return session.resume_pipeline(
                    arguments.get("run_id") or None,
                    continue_without_teikr=bool(arguments.get("continue_without_teikr", False)),
                )
            except ValueError as e:
                raise MCPToolError(str(e))
        if tool_name == "health_check":
            return {"session_available": True, "compare_running": session.is_compare_running()}
        raise MCPToolError(f"unknown tool: {tool_name}")

    def read_resource(self, name: str) -> dict:
        """Read one resource by name. The counterpart to ``dispatch``.

        Kept separate from the tool dispatch rather than folded into it: a
        resource takes no arguments and changes nothing, and a client that
        can only read should not have to go through the surface that acts.
        """
        session = self._resolve_session()
        if name == "current_file":
            return {"path": session.get_current_file()}
        if name == "marks":
            return {"marks": list(session.list_marks())}
        if name == "compare_status":
            return {
                "running": session.is_compare_running(),
                "mode": session.get_compare_mode(),
                "prevalidations_running": session.get_prevalidations_running(),
            }
        if name == "compare_results":
            return session.compare_results()
        if name == "compare_settings":
            return session.get_compare_settings()
        if name == "classifiers":
            return session.list_classifiers()
        if name == "pipelines":
            return session.list_pipelines()
        if name == "directory_profiles":
            return session.list_directory_profiles()
        if name == "pipeline_status":
            return session.pipeline_status()
        if name == "pipeline_history":
            return session.pipeline_history()
        raise MCPToolError(f"unknown resource: {name}")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> bool:
        """Serve until stopped. Returns False without serving when it must not.

        Called on its own thread from ``app_qt.py``; called directly (and
        left to block) from ``app_headless.py``. A missing SDK is not an
        error: this is an optional dependency and a user who never wanted
        MCP should not see a failure for it.
        """
        refusal = self.refuses_to_start()
        if refusal:
            logger.warning(_("MCP server not started: {0}").format(refusal))
            return False

        try:
            from mcp.server import MCPServer  # noqa: F401
        except ImportError:
            logger.info(
                _(
                    "MCP server not started: the 'mcp' package is not installed (see "
                    "requirements-optional.txt)"
                )
            )
            return False

        self._running = True
        try:
            self._serve()
            return True
        except Exception as e:
            logger.error(_("MCP server stopped: {0}").format(e))
            return False
        finally:
            self._running = False

    def stop(self) -> None:
        """Mark it stopped. The listener itself ends with the process.

        ``MCPServer.run`` blocks and exposes no shutdown, so there is
        nothing to call. The thread it runs on is a daemon, so process exit
        ends it -- which is enough for an app-lifetime server, and would not
        be for one that needed restarting in place.
        """
        self._running = False

    def is_running(self) -> bool:
        return self._running

    def _serve(self) -> None:
        """Build the SDK server and serve it. The only SDK-dependent code.

        ``run`` is synchronous and blocks, which is what the calling thread
        is for -- see :meth:`start`.
        """
        from mcp.server import MCPServer

        server = MCPServer("Weidr")
        self._server = server
        self._register_tools(server)
        self._register_resources(server)
        server.run(transport="streamable-http", host=self._host, port=self._port)

    def _register_tools(self, server) -> None:
        """Bind each tool to a handler whose signature *is* its schema.

        The SDK derives a tool's parameters from the handler's annotations,
        so these are written out rather than generated from a ``**kwargs``
        shim -- a shim would advertise a tool that takes no arguments, and a
        client would have no way to call it properly. Descriptions come from
        ``tool_descriptors`` so the catalogue stays the one place they are
        said.
        """
        described = {d["name"]: d["description"] for d in tool_descriptors()}

        @server.tool(name="get_current_file", description=described["get_current_file"])
        def get_current_file() -> dict:
            return self.dispatch("get_current_file")

        @server.tool(name="go_to_file", description=described["go_to_file"])
        def go_to_file(path: str) -> dict:
            return self.dispatch("go_to_file", {"path": path})

        @server.tool(name="go_to_index", description=described["go_to_index"])
        def go_to_index(index: int) -> dict:
            return self.dispatch("go_to_index", {"index": index})

        @server.tool(name="next_file", description=described["next_file"])
        def next_file() -> dict:
            return self.dispatch("next_file")

        @server.tool(name="previous_file", description=described["previous_file"])
        def previous_file() -> dict:
            return self.dispatch("previous_file")

        @server.tool(name="get_index", description=described["get_index"])
        def get_index() -> dict:
            return self.dispatch("get_index")

        @server.tool(name="set_base_dir", description=described["set_base_dir"])
        def set_base_dir(path: str) -> dict:
            return self.dispatch("set_base_dir", {"path": path})

        @server.tool(name="open_file_list", description=described["open_file_list"])
        def open_file_list(
            list_path: str, path_column: str | None = None,
            filter_column: str | None = None, filter_value: str | None = None,
            sort_column: str | None = None, descending: bool | None = None,
        ) -> dict:
            return self.dispatch("open_file_list", {
                "list_path": list_path, "path_column": path_column,
                "filter_column": filter_column, "filter_value": filter_value,
                "sort_column": sort_column, "descending": descending,
            })

        @server.tool(name="close_file_list", description=described["close_file_list"])
        def close_file_list() -> dict:
            return self.dispatch("close_file_list", {})

        @server.tool(name="get_file_record", description=described["get_file_record"])
        def get_file_record(path: str | None = None) -> dict:
            return self.dispatch("get_file_record", {"path": path})

        @server.tool(name="get_file_list", description=described["get_file_list"])
        def get_file_list() -> dict:
            return self.dispatch("get_file_list", {})

        @server.tool(name="export_file_list", description=described["export_file_list"])
        def export_file_list(out_path: str) -> dict:
            return self.dispatch("export_file_list", {"out_path": out_path})

        @server.tool(name="hide_current_file", description=described["hide_current_file"])
        def hide_current_file(path: str | None = None) -> dict:
            return self.dispatch("hide_current_file", {"path": path})

        @server.tool(name="delete_file", description=described["delete_file"])
        def delete_file(path: str) -> dict:
            return self.dispatch("delete_file", {"path": path})

        @server.tool(name="list_marks", description=described["list_marks"])
        def list_marks() -> dict:
            return self.dispatch("list_marks")

        @server.tool(name="toggle_mark", description=described["toggle_mark"])
        def toggle_mark(path: str | None = None) -> dict:
            return self.dispatch("toggle_mark", {"path": path})

        @server.tool(name="go_to_mark", description=described["go_to_mark"])
        def go_to_mark(backward: bool = False) -> dict:
            return self.dispatch("go_to_mark", {"backward": backward})

        @server.tool(name="clear_marks", description=described["clear_marks"])
        def clear_marks() -> dict:
            return self.dispatch("clear_marks")

        @server.tool(name="add_marks_series", description=described["add_marks_series"])
        def add_marks_series() -> dict:
            return self.dispatch("add_marks_series")

        @server.tool(name="move_marks", description=described["move_marks"])
        def move_marks(target_dir: str, copy: bool = False) -> dict:
            return self.dispatch("move_marks", {"target_dir": target_dir, "copy": copy})

        @server.tool(name="convert_to_jpg", description=described["convert_to_jpg"])
        def convert_to_jpg(overwrite_existing: bool = False) -> dict:
            return self.dispatch("convert_to_jpg", {"overwrite_existing": overwrite_existing})

        @server.tool(name="convert_svg_to_png", description=described["convert_svg_to_png"])
        def convert_svg_to_png(overwrite_existing: bool = False) -> dict:
            return self.dispatch("convert_svg_to_png", {"overwrite_existing": overwrite_existing})

        @server.tool(name="scale_images", description=described["scale_images"])
        def scale_images(target_side: int = 320) -> dict:
            return self.dispatch("scale_images", {"target_side": target_side})

        @server.tool(name="strip_video_metadata", description=described["strip_video_metadata"])
        def strip_video_metadata() -> dict:
            return self.dispatch("strip_video_metadata")

        @server.tool(name="run_compare", description=described["run_compare"])
        def run_compare(mode: str | None = None, find_duplicates: bool = False, run_mode: str = "GROUP") -> dict:
            return self.dispatch("run_compare", {
                "mode": mode, "find_duplicates": find_duplicates, "run_mode": run_mode,
            })

        @server.tool(name="run_search", description=described["run_search"])
        def run_search(
            mode: str | None = None,
            search_text: str | None = None,
            search_text_negative: str | None = None,
            search_media_path: str | None = None,
            negative_search_media_path: str | None = None,
        ) -> dict:
            return self.dispatch("run_search", {
                "mode": mode,
                "search_text": search_text, "search_text_negative": search_text_negative,
                "search_media_path": search_media_path,
                "negative_search_media_path": negative_search_media_path,
            })

        @server.tool(name="set_compare_settings", description=described["set_compare_settings"])
        def set_compare_settings(settings: dict) -> dict:
            return self.dispatch("set_compare_settings", {"settings": settings})

        @server.tool(name="run_image_generation", description=described["run_image_generation"])
        def run_image_generation(edit_suffix: str | None = None, target_dir: str | None = None) -> dict:
            return self.dispatch(
                "run_image_generation", {"edit_suffix": edit_suffix, "target_dir": target_dir},
            )

        @server.tool(name="extract_peek_frames", description=described["extract_peek_frames"])
        def extract_peek_frames(
            media_path: str | None = None, k: int | None = None,
            fps: float | None = None, target_dir: str | None = None,
        ) -> dict:
            return self.dispatch("extract_peek_frames", {
                "media_path": media_path, "k": k, "fps": fps, "target_dir": target_dir,
            })

        @server.tool(name="extract_peek_frames_batch", description=described["extract_peek_frames_batch"])
        def extract_peek_frames_batch(
            k: int | None = None, fps: float | None = None, target_dir: str | None = None,
        ) -> dict:
            return self.dispatch("extract_peek_frames_batch", {
                "k": k, "fps": fps, "target_dir": target_dir,
            })

        @server.tool(name="extract_frames", description=described["extract_frames"])
        def extract_frames(
            strategy: str | None = None, media_path: str | None = None,
            k: int | None = None, fps: float | None = None,
            target_dir: str | None = None, action_name: str | None = None,
            kind: str | None = None, start_slot: int = 0,
            sample_ratio: float | None = None,
        ) -> dict:
            return self.dispatch("extract_frames", {
                "strategy": strategy, "media_path": media_path, "k": k, "fps": fps,
                "target_dir": target_dir, "action_name": action_name, "kind": kind,
                "start_slot": start_slot, "sample_ratio": sample_ratio,
            })

        @server.tool(name="extract_frames_batch", description=described["extract_frames_batch"])
        def extract_frames_batch(
            strategy: str | None = None, k: int | None = None, fps: float | None = None,
            target_dir: str | None = None, action_name: str | None = None,
            kind: str | None = None, start_slot: int = 0,
            sample_ratio: float | None = None,
        ) -> dict:
            return self.dispatch("extract_frames_batch", {
                "strategy": strategy, "k": k, "fps": fps, "target_dir": target_dir,
                "action_name": action_name, "kind": kind,
                "start_slot": start_slot, "sample_ratio": sample_ratio,
            })

        @server.tool(name="find_trigger", description=described["find_trigger"])
        def find_trigger(
            action_name: str, kind: str = "classifier_action", media_path: str | None = None,
            start_slot: int = 0, sample_ratio: float | None = None,
        ) -> dict:
            return self.dispatch("find_trigger", {
                "action_name": action_name, "kind": kind, "media_path": media_path,
                "start_slot": start_slot, "sample_ratio": sample_ratio,
            })

        @server.tool(name="list_trigger_actions", description=described["list_trigger_actions"])
        def list_trigger_actions() -> dict:
            return self.dispatch("list_trigger_actions")

        @server.tool(name="ask_llm_question", description=described["ask_llm_question"])
        def ask_llm_question(
            question: str, media_path: str | None = None, model: str | None = None,
            use_cache: bool = True,
        ) -> dict:
            return self.dispatch("ask_llm_question", {
                "question": question, "media_path": media_path, "model": model,
                "use_cache": use_cache,
            })

        @server.tool(name="ask_llm_about_media", description=described["ask_llm_about_media"])
        def ask_llm_about_media(
            prompt: str, media_path: str | None = None, model: str | None = None,
            include_metadata: bool = False, include_reasoning: bool = False,
        ) -> dict:
            return self.dispatch("ask_llm_about_media", {
                "prompt": prompt, "media_path": media_path, "model": model,
                "include_metadata": include_metadata, "include_reasoning": include_reasoning,
            })

        @server.tool(name="set_prevalidations_running", description=described["set_prevalidations_running"])
        def set_prevalidations_running(enabled: bool) -> dict:
            return self.dispatch("set_prevalidations_running", {"enabled": enabled})

        @server.tool(name="run_pipeline", description=described["run_pipeline"])
        def run_pipeline(
            pipeline_name: str, profile_name: str | None = None,
            continue_without_teikr: bool = False,
            list_path: str | None = None, path_column: str | None = None,
            filter_column: str | None = None, filter_value: str | None = None,
            open_list: bool = False,
        ) -> dict:
            return self.dispatch("run_pipeline", {
                "pipeline_name": pipeline_name, "profile_name": profile_name,
                "continue_without_teikr": continue_without_teikr,
                "list_path": list_path, "path_column": path_column,
                "filter_column": filter_column, "filter_value": filter_value,
                "open_list": open_list,
            })

        @server.tool(name="stop_pipeline", description=described["stop_pipeline"])
        def stop_pipeline(run_id: str | None = None) -> dict:
            return self.dispatch("stop_pipeline", {"run_id": run_id})

        @server.tool(name="resume_pipeline", description=described["resume_pipeline"])
        def resume_pipeline(run_id: str | None = None, continue_without_teikr: bool = False) -> dict:
            return self.dispatch("resume_pipeline", {
                "run_id": run_id, "continue_without_teikr": continue_without_teikr,
            })

        @server.tool(name="health_check", description=described["health_check"])
        def health_check() -> dict:
            return self.dispatch("health_check")

    def _register_resources(self, server) -> None:
        """Bind each resource to a reader, by URI.

        A loop rather than one decorated function per resource: unlike a
        tool, a resource has no parameters, so there is no signature that
        would differ between them.

        The name is captured by a factory rather than by a default argument.
        The SDK reads a handler's signature as its schema -- the same thing
        that gives tools their parameters -- so a captured default would
        advertise the internal name as something a client passes in, on a
        surface that is supposed to take nothing.
        """
        for descriptor in resource_descriptors():
            server.resource(
                descriptor["uri"],
                name=descriptor["name"],
                description=descriptor["description"],
            )(self._resource_reader(descriptor["name"]))

    def _resource_reader(self, name: str):
        """A zero-argument reader bound to one resource name."""
        def read() -> dict:
            return self.read_resource(name)
        return read
