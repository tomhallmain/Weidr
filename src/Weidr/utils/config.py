import json
import os
import shutil
import subprocess
import sys

from Weidr.image.image_edit_configuration import ImageEditConfiguration
from Weidr.utils.constants import CompareMode, Sort, SortBy
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.repo_paths import is_compiled, resource_root, user_root
from Weidr.utils.running_tasks_registry import running_tasks_registry
from Weidr.utils.utils import Utils
from Weidr.utils.subprocess_flags import NO_CONSOLE_WINDOW
from Weidr.utils.translations import _

logger = get_logger("config")


class Config:
    CONFIGS_DIR_LOC = os.path.join(user_root(), "configs")
    EXAMPLE_CONFIG_LOC = os.path.join(resource_root(), "configs", "config_example.json")
    # JSON files in configs/ that are never a config to load.
    _NON_CONFIG_FILES = ("config_example.json", "suggested_classifier_models.json")

    # Registry of config keys that the Help/Config dialog exposes as editable.
    # Maps key → expected Python type for conversion:
    #   bool  — value is already a bool (checkbox); stored as-is
    #   int   — value is a str; parsed with int()
    #   float — value is a str; parsed with float()
    #   str   — value is a str; stored as-is (stripped)
    #   None  — nullable str: empty string is stored as Python None
    DIALOG_FIELDS: dict[str, type | None] = {
        # General
        "always_open_new_windows":             bool,
        "show_negative_prompt":                bool,
        "media_volume_use_eq":                 bool,
        "show_toasts":                         bool,
        "toasts_persist_seconds":              int,
        "title_notify_persist_seconds":        int,
        "font_size":                           int,
        "default_main_window_size":            str,
        "default_secondary_window_size":       str,
        "background_opacity":                  float,
        # Slideshow
        "slideshow_interval_seconds":          int,
        "slideshow_dynamic_video_max_seconds": float,
        "slideshow_dynamic_gif_max_seconds":   float,
        "slideshow_dynamic_pdf_max_pages":     int,
        # Comparison / search
        "max_search_results":                  int,
        "text_embedding_search_presets_exclusive": bool,
        "threshold_potential_duplicate_embedding": float,
        "threshold_potential_duplicate_color": int,
        "compare_embedding_dynamic_media_sample_ratio": float,
        "compare_embedding_dynamic_media_max_samples":  int,
        # Pipeline batch dispatch
        "pipeline_generate_batch_size":        int,
        "pipeline_scramble_batch_size":        int,
        # File operations / marks
        "image_tagging_enabled":               bool,
        "escape_backslash_filepaths":          bool,
        "delete_instantly":                    bool,
        "trash_folder":                        None,
        "clear_marks_with_errors_after_move":  bool,
        "move_marks_overwrite_existing_file":  bool,
        "file_actions_history_max":            int,
        # Image edits
        "preview_random_edits":                bool,
        # File check
        "file_check_interval_seconds":         int,
        "file_check_skip_if_n_files_over":     int,
        # Screenshots
        "screenshot_directory":                None,
        "save_screenshot_to_same_dir":         bool,
        # PEEK frame detection
        "enable_peek_frame_detection":         bool,
        "peek_device":                         str,
        "peek_default_k":                      int,
        "peek_default_fps":                    float,
        "peek_max_candidate_frames":           int,
        "peek_max_frames_per_media":           int,
        "peek_minutes_per_extra_frame":        float,
        "peek_max_video_duration_seconds":     int,
        "peek_output_directory":               None,
        "peek_save_to_same_dir":               bool,
        "frame_extraction_last_frame_lookback_seconds": float,
        "frame_extraction_skip_duplicate_frames": bool,
        "frame_extraction_use_first_frame":     bool,
        "frame_extraction_use_last_frame":      bool,
        "frame_extraction_use_trigger":         bool,
        "frame_extraction_trigger_action":      None,
        "frame_extraction_trigger_kind":        str,
        # Prevalidation (dynamic media)
        "enable_prevalidations":               bool,
        "prevalidate_on_direct_media_display": bool,
        "dynamic_media_min_sample_count":      int,
        "dynamic_media_max_sample_frames":     int,
        "dynamic_media_max_sample_pages":      int,
        "dynamic_media_max_sample_duration_seconds": int,
        "dynamic_media_max_sample_size_mb":    int,
        # Directory load
        "enable_file_metadata_cache":          bool,
        # Large images
        "large_image_dim_threshold_px":        int,
        "large_image_preview_overscan":        float,
        "large_image_preview_max_dim":         int,
        "large_image_enable_hq_idle_downscale": bool,
        "large_image_enable_full_res_promotion": bool,
        "large_image_hq_downscale_ratio_threshold": float,
        "large_image_promotion_min_free_ram_gb": float,
        "large_image_promotion_max_estimated_mb": int,
        "large_image_promotion_available_ram_fraction": float,
        # External tools
        "gimp_exe_loc":                        None,
        "gimp_locale":                         None,
        "sd_prompt_reader_loc":                None,
        "chromium_exe_loc":                    None,
        # LLM
        "llm_enabled":                         bool,
        "llm_backend":                         str,
        "llm_base_url":                        str,
        "llm_api_key":                         str,
        "llm_model_name":                      str,
        "llm_classifier_model":                str,
        "llm_chat_model":                      str,
        "llm_supports_vision":                 str,
        "llm_supports_video":                  str,
        "llm_thinking_model":                  str,
        "llm_timeout_seconds":                 float,
        "llm_classifier_timeout_seconds":      float,
        "llm_image_max_dim":                   int,
        "llm_send_images_as_jpeg":             bool,
        "llm_max_concurrent_requests":         int,
        "llm_use_streaming":                   bool,
        "llm_stream_redundancy":               bool,
        "llm_track_prompts_and_responses":     bool,
        "llm_context_length":                  int,
        "llm_keep_alive":                      str,
        "llm_daily_request_limit":             int,
        "llm_audio_enabled":                   bool,
        "llm_audio_base_url":                  str,
        "llm_audio_language":                  str,
        "llm_audio_timeout_seconds":           float,
        "llm_audio_max_seconds":               float,
        "llm_task_context":                    str,
        "llm_refusal_retries":                 int,
        "llm_refusal_retry_temperature":       float,
        "llm_refusal_retry_model":             str,
        "llm_refusal_retry_backend":           str,
        "llm_refusal_retry_base_url":          str,
        "llm_refusal_retry_api_key":           str,
        "llm_refusal_retry_timeout_seconds":   float,
    }

    @staticmethod
    def resolve_config_path():
        """Resolve the active config file path, preferring config.json."""
        configs_dir = os.environ.get("WEIDR_CONFIGS_DIR") or Config.CONFIGS_DIR_LOC
        configs = []
        if os.path.isdir(configs_dir):
            configs = [f.path for f in os.scandir(configs_dir) if f.is_file() and f.path.endswith(".json")]
        config_path = None
        for candidate in configs:
            basename = os.path.basename(candidate)
            if basename == "config.json":
                config_path = candidate
                break
            if basename not in Config._NON_CONFIG_FILES:
                config_path = candidate
        if config_path is None:
            config_path = Config._seed_config(configs_dir) if is_compiled() else Config.EXAMPLE_CONFIG_LOC
        return config_path

    @staticmethod
    def _seed_config(configs_dir):
        """Copy the shipped example config to *configs_dir*/config.json.

        persist() writes back to the file it loaded, and a build's
        config_example.json sits in the build folder, which a new build
        replaces and which may not be writable.
        """
        config_path = os.path.join(configs_dir, "config.json")
        try:
            os.makedirs(configs_dir, exist_ok=True)
            shutil.copyfile(Config.EXAMPLE_CONFIG_LOC, config_path)
        except OSError as e:
            logger.error(
                _("Unable to create {0} from the example config: {1}").format(config_path, e)
            )
            return Config.EXAMPLE_CONFIG_LOC
        return config_path

    def __init__(self):
        self.dict = {}
        self.locale = Utils.get_default_user_language()
        self.foreground_color = None
        self.background_color = None
        self.background_opacity = 1.0
        self.toast_color_warning = None
        self.toast_color_success = None
        self.debug = False
        self.debug2 = False
        self.log_level = "info"
        self.clip_model = "ViT-B/32"
        self.clap_model = "laion/clap-htsat-unfused"
        self.compare_mode = CompareMode.CLIP_EMBEDDING
        self.max_search_results = 50
        self.file_actions_history_max = 200
        self.file_actions_window_rows_max = 300
        self.search_only_return_closest = False
        self.store_checkpoints = False
        self.embedding_similarity_threshold = 0.9
        self.color_diff_threshold = 15
        self.escape_backslash_filepaths = False
        self.file_counter_limit = 40000
        self.fill_canvas = False
        self.screenshot_directory = None
        self.save_screenshot_to_same_dir = True
        # Preview a random edit (modify / scramble) and let the user reroll it
        # before anything is written; False runs the edit and writes at once.
        self.preview_random_edits = True
        # PEEK frame detection (optional dependency -- see image/peek_frame_selector.py).
        self.enable_peek_frame_detection = False
        self.peek_device = "auto"
        self.peek_default_k = 4
        self.peek_default_fps = 2.0
        # Starting points, not tuned against real use yet.
        self.peek_max_candidate_frames = 300
        self.peek_max_frames_per_media = 12
        # One extra extracted frame per this many minutes of video, on top of
        # peek_default_k, before peek_max_frames_per_media caps the total.
        self.peek_minutes_per_extra_frame = 2.0
        # Extraction is refused above this duration (0 disables the check).
        self.peek_max_video_duration_seconds = 600
        self.peek_output_directory = None
        self.peek_save_to_same_dir = True
        # How far back from the end the "last frame" strategy seeks before
        # decoding forward to the final frame. Seeking to the duration itself
        # lands past every frame.
        self.frame_extraction_last_frame_lookback_seconds = 2.0
        # Don't write a frame that was already extracted from the same file by
        # an earlier run or a different strategy.
        self.frame_extraction_skip_duplicate_frames = True
        # Which strategies one "extract frames" run uses. They all run in the
        # same pass and share the duplicate check, so a frame two of them pick
        # is written once; switch off whichever are not wanted. PEEK joins in
        # when enable_peek_frame_detection is on and the package is installed.
        self.frame_extraction_use_first_frame = True
        self.frame_extraction_use_last_frame = True
        self.frame_extraction_use_trigger = True
        # The action the trigger strategy scans for. Unset, that strategy is
        # skipped rather than asking -- a run never stops to be configured.
        self.frame_extraction_trigger_action = None
        self.frame_extraction_trigger_kind = "classifier_action"
        self.browse_recursive = False
        self.sidebar_visible = True
        self.image_tagging_enabled = True
        self.print_settings = True
        self.show_toasts = True
        self.slideshow_interval_seconds = 7
        # Video/GIF: seconds; PDF: page budget. See slideshow_dynamic_policy. Default -1 = intrinsic.
        self.slideshow_dynamic_video_max_seconds = -1.0
        self.slideshow_dynamic_gif_max_seconds = -1.0
        self.slideshow_dynamic_pdf_max_pages = -1
        self.file_check_interval_seconds = 10
        self.file_check_skip_if_n_files_over = 5000
        self.enable_file_metadata_cache = False
        self.large_image_dim_threshold_px = 5000
        self.large_image_preview_overscan = 1.5
        self.large_image_preview_max_dim = 4096
        self.large_image_enable_hq_idle_downscale = True
        self.large_image_enable_full_res_promotion = True
        self.large_image_hq_downscale_ratio_threshold = 1.8
        self.large_image_promotion_min_free_ram_gb = 1.0
        self.large_image_promotion_max_estimated_mb = 512
        self.large_image_promotion_available_ram_fraction = 0.25
        self.default_main_window_size = "1400x950"
        self.default_secondary_window_size = "600x700"
        self.sort_by = SortBy.NAME
        self.compare_group_sort = Sort.DESC
        self.toasts_persist_seconds = 2
        self.title_notify_persist_seconds = 5
        self.delete_instantly = False
        self.clear_marks_with_errors_after_move = False
        self.move_marks_overwrite_existing_file = False
        self.marked_file_svg_move_type = "svg"  # "svg" = move/copy the SVG; "png" = move/copy the generated PNG
        self.trash_folder = None
        self.sd_prompt_reader_loc = None
        self.siglip_enable_large_model = False
        self.xvlm_loc = None
        self.xvlm_model_loc = None
        self.xvlm_model_size = "4m"
        self.laion_enable_half_precision = False
        self.eva_clip_model = "EVA01-g-14"
        self.eva_clip_half_precision = False
        self.metaclip_model = "facebook/metaclip-fullcc2.5b-h14-400m"
        self.metaclip_half_precision = False
        self.vjepa2_model = "facebook/vjepa2-vitl-fpc64-256"
        self.vjepa2_num_frames = 16
        self.vjepa2_half_precision = False
        self.insightface_model = "buffalo_l"
        self.insightface_det_thresh = 0.5
        self.always_open_new_windows = False
        self.image_types = [
            ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp",
            ".heic", ".heif", ".avif", ".ico",
            ".jfif", ".jpe", ".pjpeg", ".pjp",
            ".apng", ".jxl",
            ".dib", ".psd",
        ]
        self.video_types = [
            ".mp4", ".mkv", ".avi", ".wmv", ".mov", ".flv",
            ".webm", ".m4v", ".ogv", ".mpeg", ".mpg",
        ]
        self.audio_types = [
            ".mp3", ".flac", ".ogg", ".opus", ".wav", ".m4a", ".m4b",
            ".aac", ".wma", ".weba", ".aiff", ".aif", ".au", ".ape", ".wv", ".mka",
        ]
        self.enable_audio = True
        self.enable_images = True
        self.image_classifier_models = []
        self.audio_classifier_models = []
        self.enable_videos = True
        self.enable_gifs = True
        self.enable_pdfs = False
        self.enable_epubs = False
        self.enable_svgs = False  # SVG support is disabled by default
        self.enable_html = True
        self.directories_to_search_for_related_images = []
        self.font_size = 8
        self.threshold_potential_duplicate_color = 50
        self.threshold_potential_duplicate_embedding = 0.99
        self.use_file_paths_json = False # TODO update the JSON for this
        self.file_paths_json_path = os.path.join(user_root(), "file_paths.json") # TODO update the JSON for this
        self.text_embedding_search_presets = []
        self.text_embedding_search_preset_index = -1
        self.text_embedding_search_presets_exclusive = False
        self.enable_prevalidations = True
        # Run prevalidations on direct-display paths too (go-to-file, Home/End
        # in compare modes, related image / temp media canvas advisory check).
        self.prevalidate_on_direct_media_display = True
        # Slideshow: prevalidate the upcoming slide while the current one is
        # shown (dynamic media only), checking at most max_candidates files
        # ahead; start_delay_seconds delays the start after a slide appears.
        self.slideshow_early_prevalidation = True
        self.slideshow_early_prevalidation_max_candidates = 10
        self.slideshow_early_prevalidation_start_delay_seconds = 0.0
        # Dynamic media prevalidation sampling bounds.
        self.dynamic_media_min_sample_count = 4
        self.dynamic_media_max_sample_frames = 20
        self.dynamic_media_max_sample_pages = 40
        # Maximum video duration (in seconds) to sample for prevalidation.
        # Sampling is confined to the first N seconds; frames beyond this point
        # are never decoded.  Set to 0 to disable the cap (sample the full video).
        self.dynamic_media_max_sample_duration_seconds = 600
        # File-size threshold (in MB) above which the duration cap is scaled down
        # proportionally.  A file twice this size gets half the duration cap, etc.,
        # with a floor of 30 s.  Set to 0 to disable size-based scaling.
        self.dynamic_media_max_sample_size_mb = 500
        # Embedding compare jobs (CLIP/SigLIP/FLAVA/etc.): combine embeddings from
        # multiple sampled frames/pages of video/GIF/PDF media into one mean-pooled,
        # re-normalized vector instead of embedding only the first frame. Reuses the
        # same FrameCache sampling primitives as prevalidation, but with its own
        # (smaller) sample cap since each sample costs a full model forward pass.
        self.compare_embedding_dynamic_media_sample_ratio = 0.1
        self.compare_embedding_dynamic_media_max_samples = 6
        # CLAP audio embedding: single fixed-length window per file (no
        # multi-segment sampling yet, mirroring Track B's own first-pass scope).
        self.compare_embedding_clap_max_duration_seconds = 10.0
        self.pipeline_generate_batch_size = 150
        self.pipeline_scramble_batch_size = 100
        self.show_negative_prompt = True
        self.teikr_client_port = 6000
        self.teikr_client_password = "<PASSWORD>"
        self.refacdir_client_port = 6001
        self.refacdir_client_password = "<PASSWORD>"
        self.mcp_server_host = "localhost"
        # Falsy = disabled. Loopback-only until token auth is implemented --
        # see extensions/mcp_server.py's MCPServerExtension.refuses_to_start().
        self.mcp_server_port = 0
        self.mcp_server_token = ""
        # Local LLM server (Basalt, Ollama, llama.cpp, ...). Empty URL and model
        # fall back to the backend's default URL and the server's first model;
        # the per-purpose models fall back to llm_model_name.
        self.llm_enabled = False
        self.llm_backend = "openai_compatible"
        self.llm_base_url = ""
        self.llm_api_key = ""
        self.llm_model_name = ""
        self.llm_classifier_model = ""
        self.llm_chat_model = ""
        # "auto", "true" or "false".
        self.llm_supports_vision = "auto"
        self.llm_supports_video = "auto"
        self.llm_thinking_model = "auto"
        self.llm_timeout_seconds = 180.0
        # Short, because a prevalidation waits on it before the slide shows.
        self.llm_classifier_timeout_seconds = 30.0
        self.llm_image_max_dim = 1536
        # Every image sent to the LLM as JPEG without metadata (EXIF, text chunks).
        self.llm_send_images_as_jpeg = False
        # Requests sent to the server at once; match the server's own limit
        # (Basalt: --max-running, default 1).
        self.llm_max_concurrent_requests = 1
        self.llm_use_streaming = False
        self.llm_stream_redundancy = False
        self.llm_thinking_budget_chars = None
        self.llm_track_prompts_and_responses = False
        # Ollama's native API only: context size in tokens (0 = the model's
        # default) and how long the model stays loaded ("" = server default,
        # e.g. "10m", or seconds; -1 = always).
        self.llm_context_length = 0
        self.llm_keep_alive = ""
        # Requests per day to an LLM server on another machine (paid APIs);
        # 0 = no limit. Local servers are never limited.
        self.llm_daily_request_limit = 0
        # systemone audio service: yes/no questions about audio files. Needs
        # llm_enabled too. Empty URL: http://127.0.0.1:8000. Only the first
        # llm_audio_max_seconds of a file are sent.
        self.llm_audio_enabled = False
        self.llm_audio_base_url = ""
        self.llm_audio_language = "en"
        self.llm_audio_timeout_seconds = 60.0
        self.llm_audio_max_seconds = 30.0
        # Text added to the instructions of LLM questions and LLM classifiers.
        # None: the built-in text (Weidr.utils.llm_config); "": none.
        self.llm_task_context = None
        # Asked again, as a new request, after a refusal or an unreadable
        # reply: how often (0-3), at which temperature, and with which model
        # (empty: the same).
        self.llm_refusal_retries = 1
        self.llm_refusal_retry_temperature = 0.7
        self.llm_refusal_retry_model = ""
        # A server of its own for asking again (e.g. a local model behind a
        # paid API), used when the backend or the URL is set: an empty
        # backend is llm_backend, an empty URL the backend's default, an
        # empty model the server's default. Its API key is kept encrypted
        # like llm_api_key; a timeout of 0 is llm_classifier_timeout_seconds.
        self.llm_refusal_retry_backend = ""
        self.llm_refusal_retry_base_url = ""
        self.llm_refusal_retry_api_key = ""
        self.llm_refusal_retry_timeout_seconds = 0.0
        self.gimp_exe_loc = "gimp-2.10"
        # Unset by default: GIMP inherits Weidr's own resolved locale (self.locale /
        # os.environ["LANG"]) unless a GIMP-specific locale is explicitly configured.
        self.gimp_locale = None
        # Chrome/Edge/Chromium for HTML and ePub rendering; unset = auto-detect
        # (see Weidr.image.frame_cache.find_chromium_executable).
        self.chromium_exe_loc = None
        self._gimp_validated = False  # Cache for GIMP validation result
        self.gimp_gegl_enabled = True  # Will be overridden if GIMP 3 not available
        self.gimp_gegl_timeout = 60  # Timeout for GIMP operations in seconds
        self.gimp_gegl_temp_dir = None  # Custom temp directory for GIMP operations
        self.gimp_gegl_auto_cleanup = True  # Automatically clean up temporary files
        self.image_edit_configuration = ImageEditConfiguration()
        # True = per-instance EQ-based volume (current behaviour).
        # False = legacy global audio_set_volume (no EQ, shared across instances).
        self.media_volume_use_eq = True

        dict_set = False
        self.config_path = Config.resolve_config_path()

        try:
            self.dict = json.load(open(self.config_path, "r"))
            dict_set = True
        except Exception as e:
            logger.error(e)
            logger.error(_("Unable to load config. Check the file {0}.").format(self.config_path))

        self._migrate_legacy_keys()

        if dict_set:
            self.set_values(None, "trash_folder", "gimp_locale")
            self.chromium_exe_loc = self.dict.get("chromium_exe_loc") or None
            self.set_values(list,
                            "image_types",
                            "video_types",
                            "audio_types",
                            "text_embedding_search_presets",
                            "directories_to_search_for_related_images",
                            "image_classifier_models",
                            "audio_classifier_models")
            self.set_values(str,
                            "foreground_color",
                            "background_color",
                            "toast_color_warning",
                            "toast_color_success",
                            "locale",
                            "log_level",
                            "screenshot_directory",
                            "peek_device",
                            "peek_output_directory",
                            "default_main_window_size",
                            "default_secondary_window_size",
                            "clip_model",
                            "clap_model",
                            "file_paths_json_path",
                            "teikr_client_password",
                            "refacdir_client_password",
                            "mcp_server_host",
                            "mcp_server_token",
                            "xvlm_loc",
                            "xvlm_model_loc",
                            "xvlm_model_size",
                            "eva_clip_model",
                            "metaclip_model",
                            "vjepa2_model",
                            "insightface_model",
                            "gimp_exe_loc")
            self.set_values(bool,
                            "debug",
                            "browse_recursive",
                            "image_tagging_enabled",
                            "escape_backslash_filepaths",
                            "fill_canvas",
                            "save_screenshot_to_same_dir",
                            "preview_random_edits",
                            "enable_peek_frame_detection",
                            "frame_extraction_skip_duplicate_frames",
                            "frame_extraction_use_first_frame",
                            "frame_extraction_use_last_frame",
                            "frame_extraction_use_trigger",
                            "frame_extraction_use_first_frame",
                            "frame_extraction_use_last_frame",
                            "frame_extraction_use_trigger",
                            "peek_save_to_same_dir",
                            "enable_images",
                            "enable_videos",
                            "enable_audio",
                            "enable_gifs",
                            "enable_pdfs",
                            "enable_epubs",
                            "enable_svgs",
                            "enable_html",
                            "print_settings",
                            "show_toasts",
                            "delete_instantly",
                            "clear_marks_with_errors_after_move",
                            "move_marks_overwrite_existing_file",
                            "marked_file_svg_move_type",
                            "siglip_enable_large_model",
                            "laion_enable_half_precision",
                            "eva_clip_half_precision",
                            "metaclip_half_precision",
                            "vjepa2_half_precision",
                            "use_file_paths_json",
                            "text_embedding_search_presets_exclusive",
                            "store_checkpoints",
                            "search_only_return_closest",
                            "sidebar_visible",
                            "always_open_new_windows",
                            "enable_prevalidations",
                            "prevalidate_on_direct_media_display",
                            "show_negative_prompt",
                            "enable_file_metadata_cache",
                            "large_image_enable_hq_idle_downscale",
                            "large_image_enable_full_res_promotion",
                            "media_volume_use_eq")
            self.set_values(int,
                            "max_search_results",
                            "file_actions_history_max",
                            "file_actions_window_rows_max",
                            "color_diff_threshold",
                            "file_counter_limit",
                            "slideshow_interval_seconds",
                            "slideshow_dynamic_pdf_max_pages",
                            "file_check_interval_seconds",
                            "file_check_skip_if_n_files_over",
                            "large_image_dim_threshold_px",
                            "large_image_preview_max_dim",
                            "large_image_promotion_max_estimated_mb",
                            "toasts_persist_seconds",
                            "title_notify_persist_seconds",
                            "font_size",
                            "threshold_potential_duplicate_color",
                            "dynamic_media_min_sample_count",
                            "dynamic_media_max_sample_frames",
                            "dynamic_media_max_sample_pages",
                            "dynamic_media_max_sample_duration_seconds",
                            "dynamic_media_max_sample_size_mb",
                            "peek_default_k",
                            "peek_max_candidate_frames",
                            "peek_max_frames_per_media",
                            "peek_max_video_duration_seconds",
                            "compare_embedding_dynamic_media_max_samples",
                            "vjepa2_num_frames",
                            "teikr_client_port",
                            "refacdir_client_port",
                            "mcp_server_port")
            self.set_values(float,
                            "background_opacity",
                            "embedding_similarity_threshold",
                            "threshold_potential_duplicate_embedding",
                            "insightface_det_thresh",
                            "large_image_preview_overscan",
                            "large_image_hq_downscale_ratio_threshold",
                            "large_image_promotion_min_free_ram_gb",
                            "large_image_promotion_available_ram_fraction",
                            "compare_embedding_dynamic_media_sample_ratio",
                            "compare_embedding_clap_max_duration_seconds",
                            "peek_default_fps",
                            "peek_minutes_per_extra_frame",
                            "frame_extraction_last_frame_lookback_seconds",
                            "slideshow_dynamic_video_max_seconds",
                            "slideshow_dynamic_gif_max_seconds")
            # Optional keys: a config.json written before they existed keeps the defaults.
            for name, value_type in (
                ("slideshow_early_prevalidation", bool),
                ("slideshow_early_prevalidation_max_candidates", int),
                ("slideshow_early_prevalidation_start_delay_seconds", float),
                ("llm_enabled", bool),
                ("llm_backend", str),
                ("llm_base_url", str),
                ("llm_api_key", str),
                ("llm_model_name", str),
                ("llm_classifier_model", str),
                ("llm_chat_model", str),
                ("llm_supports_vision", str),
                ("llm_supports_video", str),
                ("llm_thinking_model", str),
                ("llm_timeout_seconds", float),
                ("llm_classifier_timeout_seconds", float),
                ("llm_image_max_dim", int),
                ("llm_send_images_as_jpeg", bool),
                ("llm_max_concurrent_requests", int),
                ("llm_use_streaming", bool),
                ("llm_stream_redundancy", bool),
                ("llm_thinking_budget_chars", int),
                ("llm_track_prompts_and_responses", bool),
                ("llm_context_length", int),
                ("llm_keep_alive", str),
                ("llm_daily_request_limit", int),
                ("llm_audio_enabled", bool),
                ("llm_audio_base_url", str),
                ("llm_audio_language", str),
                ("llm_audio_timeout_seconds", float),
                ("llm_audio_max_seconds", float),
                ("llm_task_context", str),
                ("llm_refusal_retries", int),
                ("llm_refusal_retry_temperature", float),
                ("llm_refusal_retry_model", str),
                ("llm_refusal_retry_backend", str),
                ("llm_refusal_retry_base_url", str),
                ("llm_refusal_retry_api_key", str),
                ("llm_refusal_retry_timeout_seconds", float),
            ):
                if name in self.dict:
                    self.set_values(value_type, name)

            self._rebuild_file_types()

            # Relative to the working directory, it would land wherever the
            # app was started from (the repo, or anywhere for a build).
            if self.file_paths_json_path and not os.path.isabs(self.file_paths_json_path):
                self.file_paths_json_path = os.path.join(user_root(), self.file_paths_json_path)

            if not os.environ.get("PYTEST_CURRENT_TEST"):
                try:
                    self.sd_prompt_reader_loc = self.validate_and_set_directory(key="sd_prompt_reader_loc")
                except Exception as e:
                    logger.warning(e)

            try:
                self.compare_mode = CompareMode[self.dict["compare_mode"]]
            except Exception:
                raise AssertionError("Invalid compare mode for compare_mode config setting. Must be one of CLIP_EMBEDDING, COLOR_MATCHING, COLOR_HISTOGRAM")

            try:
                self.sort_by = SortBy[self.dict["sort_by"]]
            except Exception:
                raise AssertionError("Invalid sort type for sort_by config setting. Must be one of NAME, FULL_PATH, CREATION_TIME, TYPE")

            if "compare_group_sort" in self.dict:
                try:
                    self.compare_group_sort = Sort[self.dict["compare_group_sort"]]
                except Exception:
                    raise AssertionError("Invalid value for compare_group_sort config setting. Must be one of ASC, DESC")
        else:
            self._rebuild_file_types()

        self.set_directories_to_search_for_related_images()
        self.check_image_edit_configuration()
        self.remove_example_classifier_model_details()
        self._warn_suspicious_values()
        
        # GIMP and GEGL availability will be checked lazily when first needed

        if self.print_settings:
            self.print_config_settings()

        if self.locale is None or self.locale == "":
            logger.info(_("No locale set for config file."))
            self.locale = Utils.get_default_user_language()
        os.environ["LANG"] = self.locale

    def validate_and_find_gimp(self):
        """Validate the configured GIMP installation and auto-detect if needed."""
        if self._gimp_validated:
            return  # Already validated in this session
        
        if self.gimp_exe_loc and self.gimp_exe_loc.strip():
            # Store the *resolved* executable path, not the configured name.  GIMP
            # is launched with an argv list and no shell, so nothing looks the name
            # up on PATH for us at spawn time.  Only the in-memory value changes --
            # persist() rebuilds config.json from self.dict, so the user's own
            # portable "gimp-3.0" stays in their config file.
            resolved = self._resolve_gimp_executable(self.gimp_exe_loc)
            if resolved and self._is_valid_gimp_installation(resolved):
                self.gimp_exe_loc = resolved
                logger.info(f"Using configured GIMP installation: {self.gimp_exe_loc}")
                # Check if it's GIMP 3+ for GEGL support
                self._check_gimp_version_for_gegl()
                self._gimp_validated = True
                return

        # If no valid GIMP found in config, try to auto-detect.
        # _find_gimp_unix returns bare command names; resolve those the same way.
        detected_gimp = self._resolve_gimp_executable(self._find_gimp_installation())
        self.gimp_exe_loc = detected_gimp  # Will be None if no valid GIMP installation is found
        if detected_gimp:
            logger.info(f"Auto-detected GIMP installation: {self.gimp_exe_loc}")
            # Check if it's GIMP 3+ for GEGL support
            self._check_gimp_version_for_gegl()
            self._gimp_validated = True
        else:
            logger.warning(
                _("No valid GIMP installation found. GIMP integration will not be available.")
            )
            logger.info(
                _("To enable GIMP integration, set 'gimp_exe_loc' in your config.json file.")
            )
            # No GIMP found, disable GEGL
            self.gimp_gegl_enabled = False
            self._gimp_validated = True

    @staticmethod
    def _resolve_gimp_executable(gimp_path):
        """Resolve a configured GIMP name or path to a real executable path.

        Returns None when nothing matches.  A bare command name -- the "gimp-2.10"
        default here, or the "gimp-3.0" in config_example.json -- must become a
        concrete path before launch, because GIMP is spawned from an argv list with
        no shell involved.  On POSIX execvp would still search PATH, but on Windows
        CreateProcess appends ".exe" only when the name carries no extension, and
        the ".0"/".10" of a GIMP version name reads as one: the bare name is looked
        up verbatim, is not found, and the launch dies with WinError 2.
        """
        if not gimp_path:
            return None
        if os.path.isfile(gimp_path):
            # abspath so a relative configured path survives a later cwd change.
            return os.path.abspath(gimp_path)
        return shutil.which(gimp_path)

    @staticmethod
    def gimp_version_probe_executable(executable_path):
        """Return the executable to run for a captured ``--version`` check.

        On Windows, GIMP 3.2's GUI build (gimp-X.Y.exe) prints ``--version`` to a
        console window of its own, so captured stdout is empty and a valid
        install fails validation.  The console build next to it
        (gimp-console-X.Y.exe) prints to stdout; use that when it exists.  This
        is only for probing -- GIMP is still launched through the GUI build.
        """
        if sys.platform != "win32" or not executable_path:
            return executable_path
        directory, name = os.path.split(executable_path)
        lower = name.lower()
        if lower.startswith("gimp-") and not lower.startswith("gimp-console-"):
            console_path = os.path.join(directory, "gimp-console-" + name[len("gimp-"):])
            if os.path.isfile(console_path):
                return console_path
        return executable_path

    def _is_valid_gimp_installation(self, gimp_path):
        """Check if a GIMP installation is valid and executable."""
        try:
            executable_path = self._resolve_gimp_executable(gimp_path)
            if not executable_path:
                return False

            # Test if the executable can be run (version check)
            result = subprocess.run([self.gimp_version_probe_executable(executable_path), "--version"],
                                  capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=10, creationflags=NO_CONSOLE_WINDOW)
            if result.returncode == 0 and "GNU Image Manipulation Program" in result.stdout:
                logger.debug("GIMP validation successful")
                return True
            else:
                logger.debug("GIMP validation failed - return code or output check failed")
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError, OSError) as e:
            logger.debug(f"GIMP validation exception: {type(e).__name__}: {e}")
        return False

    def _find_gimp_installation(self):
        """Auto-detect GIMP installation on the current platform."""
        if sys.platform == 'win32':
            return self._find_gimp_windows()
        else:
            return self._find_gimp_unix()

    @staticmethod
    def _windows_gimp_program_dirs():
        """Directories that may contain a ``GIMP <major>`` install folder.

        The official Windows installer offers "Install for me only", which uses
        the same ``GIMP 3\\bin\\gimp-3.x.exe`` layout as a machine-wide install
        but under ``%LOCALAPPDATA%\\Programs`` (for example
        ``C:\\Users\\<name>\\AppData\\Local\\Programs\\GIMP 3\\bin``).
        """
        local_app_data = os.environ.get("LOCALAPPDATA")
        if not local_app_data:
            local_app_data = os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return [
            r"C:\Program Files",
            r"C:\Program Files (x86)",
            os.path.join(local_app_data, "Programs"),
        ]

    def _find_gimp_windows(self):
        """Find GIMP installation on Windows.

        Newer majors are preferred across every root, so a per-user GIMP 3 is
        chosen ahead of an older GIMP 2 left in Program Files.  Within one
        version, a machine-wide install is preferred over the per-user one.
        """
        possible_paths = []
        program_dirs = [d for d in self._windows_gimp_program_dirs() if os.path.isdir(d)]
        # GIMP major versions to check (prioritize newer versions)
        gimp_major_versions = ["3", "2"]  # GIMP 3.x first, then 2.x
        # GIMP minor versions to check (in order of preference)
        gimp_minor_versions = {
            "2": ["10", "9", "8", "7", "6", "5", "4", "3", "2", "1", "0"],  # GIMP 2.x versions
            "3": ["2", "1", "0"]    # GIMP 3.x versions
        }

        for major_ver in gimp_major_versions:
            for minor_ver in gimp_minor_versions[major_ver]:
                for program_dir in program_dirs:
                    gimp_dir = f"GIMP {major_ver}"
                    bin_path = os.path.join(program_dir, gimp_dir, "bin", f"gimp-{major_ver}.{minor_ver}.exe")
                    if os.path.exists(bin_path):
                        possible_paths.append(bin_path)
                    else:
                        logger.debug(f"GIMP executable not found: {bin_path}")

        if possible_paths:
            logger.debug(f"Found {len(possible_paths)} possible GIMP paths: {possible_paths}")
        else:
            logger.debug("No possible GIMP paths found")
            
        for path in possible_paths:
            if self._is_valid_gimp_installation(path):
                logger.debug(f"Valid GIMP installation found: {path}")
                return path
            else:
                logger.debug(f"Invalid GIMP installation: {path}")
        return None

    def _find_gimp_unix(self):
        """Find GIMP installation on Unix-like systems."""
        # Common GIMP executable names
        gimp_names = ["gimp-2.10", "gimp-2.8", "gimp-3.0", "gimp-3.2", "gimp"]
        
        for name in gimp_names:
            if self._is_valid_gimp_installation(name):
                return name
        
        return None

    def _check_gimp_version_for_gegl(self):
        """Check if the current GIMP installation supports GEGL (requires GIMP 3+)."""
        try:
            if self._is_gimp_3_or_later(self.gimp_exe_loc):
                logger.debug("GIMP 3+ detected, GEGL operations enabled")
                # GEGL is already enabled by default, no need to change
            else:
                logger.warning(
                    _("GIMP 2.x or lower detected, disabling GEGL operations (requires GIMP 3+)")
                )
                self.gimp_gegl_enabled = False
        except Exception as e:
            logger.warning(_("Error checking GIMP version: {0}").format(e))
            logger.info(_("Disabling GEGL operations due to error"))
            self.gimp_gegl_enabled = False

    def _is_gimp_3_or_later(self, gimp_path):
        """Check if the GIMP installation is version 3.0 or later."""
        try:
            executable_path = self._resolve_gimp_executable(gimp_path)
            if not executable_path:
                return False

            # Test if the executable can be run (version check)
            result = subprocess.run([self.gimp_version_probe_executable(executable_path), "--version"],
                                  capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=10, creationflags=NO_CONSOLE_WINDOW)
            if result.returncode != 0:
                return False
            
            # Check version in output
            version_output = result.stdout
            if "GNU Image Manipulation Program" not in version_output:
                return False
            
            # Look for version 3.x or later
            import re
            # Try multiple patterns to handle different GIMP version output formats
            patterns = [
                r'GIMP\s+(\d+)\.(\d+)',  # "GIMP 3.0.4"
                r'Version\s+(\d+)\.(\d+)',  # "Version 3.0.4"
                r'GNU Image Manipulation Program.*?(\d+)\.(\d+)',  # "GNU Image Manipulation Program Version 3.0.4"
            ]
            
            version_match = None
            for pattern in patterns:
                version_match = re.search(pattern, version_output)
                if version_match:
                    break
            
            if version_match:
                major_version = int(version_match.group(1))
                minor_version = int(version_match.group(2))
                logger.debug(f"Parsed GIMP version: {major_version}.{minor_version}")
                if major_version >= 3:
                    return True
                elif major_version == 2 and minor_version >= 99:  # GIMP 2.99 is development version of 3.0
                    return True
            else:
                logger.debug(f"No version match found in GIMP output: {repr(version_output)}")
            
            return False
            
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError, OSError, ValueError):
            return False

    def set_directories_to_search_for_related_images(self):
        temp_list = self.directories_to_search_for_related_images[:]
        for _dir in temp_list:
            if not os.path.isdir(_dir):
                try_dir = None
                try:
                    try_dir = self.validate_and_set_directory(key=_dir, override=True)
                except Exception as e:
                    pass
                if try_dir is None:
                    logger.info(
                        _("Invalid directory to search for related images: {0}").format(_dir)
                    )
                    self.directories_to_search_for_related_images.remove(_dir)
                else:
                    self.directories_to_search_for_related_images[
                        self.directories_to_search_for_related_images.index(_dir)
                    ] = try_dir

    def check_image_edit_configuration(self):
        if not "image_edit_configuration" in self.dict or not type(self.dict["image_edit_configuration"] == dict):
            logger.info(_("Image edit configuration not found or invalid, using default values."))
        else:   
            self.image_edit_configuration.set_from_dict(self.dict["image_edit_configuration"])

    def remove_example_classifier_model_details(self):
        for i in range(len(self.image_classifier_models)):
            model_details = self.image_classifier_models[i]
            if "(be sure to change this)" in model_details["model_name"]:
                del self.image_classifier_models[i]
                break

    def _warn_suspicious_values(self) -> None:
        """Log warnings for config values that are technically valid but almost certainly wrong."""
        # Seconds values that must be at least 1 to be visible/functional
        for attr, label in (
            ("slideshow_interval_seconds",    "slideshow_interval_seconds"),
            ("file_check_interval_seconds",   "file_check_interval_seconds"),
            ("toasts_persist_seconds",        "toasts_persist_seconds"),
            ("title_notify_persist_seconds",  "title_notify_persist_seconds"),
        ):
            val = getattr(self, attr)
            if val < 1:
                logger.warning(
                    _(
                        "Config value {0}={1!r} is less than 1 second — this will likely produce "
                        "unintended behavior. Use the matching 'show_*' / enable flag to disable "
                        "the feature instead."
                    ).format(attr, val)
                )
        # Duration cap: 0 means disabled (valid); any positive value below 30 s
        # is almost certainly a unit mistake (e.g. minutes entered as seconds).
        dur = self.dynamic_media_max_sample_duration_seconds
        if 0 < dur < 30:
            logger.warning(
                _(
                    "Config value dynamic_media_max_sample_duration_seconds={0!r} is very short. "
                    "Prevalidation will only inspect the first {0} second(s) of each video. Set to "
                    "0 to disable the cap, or use a value >= 30 for a meaningful window."
                ).format(dur)
            )
        # Size threshold: 0 means disabled (valid); very small values would
        # aggressively scale down almost every video, probably unintentionally.
        size_mb = self.dynamic_media_max_sample_size_mb
        if 0 < size_mb < 10:
            logger.warning(
                _(
                    "Config value dynamic_media_max_sample_size_mb={0!r} is very small. Almost "
                    "every video will have its prevalidation duration scaled down. Set to 0 to "
                    "disable size-based scaling, or use a value >= 10."
                ).format(size_mb)
            )
        for attr, label in (
            ("slideshow_dynamic_video_max_seconds", "slideshow_dynamic_video_max_seconds"),
            ("slideshow_dynamic_gif_max_seconds", "slideshow_dynamic_gif_max_seconds"),
        ):
            val = float(getattr(self, attr))
            if val < 0:
                continue
            if 0 < val < 0.25:
                logger.warning(
                    _(
                        "Config value {0}={1!r} is very short for slideshow dynamic media. Slides "
                        "may advance almost immediately."
                    ).format(label, val)
                )

    def validate_and_set_directory(self, key, override=False):
        loc = key if override else self.dict[key]
        if loc and loc.strip() != "":
            if "{HOME}" in loc:
                loc = loc.strip().replace("{HOME}", os.path.expanduser("~"))
            if not os.path.isdir(loc):
                raise Exception(f"Invalid location provided for {key}: {loc}")
            return loc
        return None

    def _migrate_legacy_keys(self) -> None:
        """Rename old config keys so the rest of loading can use the current names."""
        if "file_types" in self.dict:
            self.dict["image_types"] = list(self.dict["file_types"])
        if "image_classifier_h5_models" in self.dict and "image_classifier_models" not in self.dict:
            self.dict["image_classifier_models"] = self.dict["image_classifier_h5_models"]
            logger.info(_("Migrated 'image_classifier_h5_models' → 'image_classifier_models'"))
        for suffix in ("port", "password"):
            old_key, new_key = f"sd_runner_client_{suffix}", f"teikr_client_{suffix}"
            if old_key in self.dict and new_key not in self.dict:
                self.dict[new_key] = self.dict[old_key]
                logger.info(_("Migrated '{0}' → '{1}'").format(old_key, new_key))
        if "image_browse_recursive" in self.dict and "browse_recursive" not in self.dict:
            self.dict["browse_recursive"] = self.dict["image_browse_recursive"]
            logger.info(_("Migrated 'image_browse_recursive' → 'browse_recursive'"))
        vt = self.dict.get("video_types")
        if isinstance(vt, list) and ".m4a" in vt:
            self.dict["video_types"] = [e for e in vt if e != ".m4a"]
            logger.info(_("Removed '.m4a' from video_types (not a video extension)"))
        v = self.dict.get("directories_to_search_for_related_images")
        if isinstance(v, str):
            self.dict["directories_to_search_for_related_images"] = [v] if v else []
            logger.info(_("Migrated 'directories_to_search_for_related_images': string → list"))

    def set_values(self, type, *names):
        for name in names:
            if type:
                try:
                    if self.dict[name] is not None:
                        setattr(self, name, type(self.dict[name]))
                except Exception as e:
                    logger.error(e)
                    logger.warning(
                        _(
                            "Failed to set {0} from config.json file. Ensure the value is set and "
                            "of the correct type."
                        ).format(name)
                    )
            else:
                try:
                    setattr(self, name, self.dict[name])
                except Exception as e:
                    logger.error(e)
                    logger.warning(
                        _("Failed to set {0} from config.json file. Ensure the key is set.").format(name)
                    )

    def _build_persisted_config_dict(self):
        """Build a config dict preserving unknown keys and updated runtime values."""
        persisted = dict(self.dict) if isinstance(self.dict, dict) else {}
        persisted["image_classifier_models"] = list(self.image_classifier_models)
        persisted["audio_classifier_models"] = list(self.audio_classifier_models)
        persisted["enable_prevalidations"] = bool(self.enable_prevalidations)
        persisted["compare_group_sort"] = self.compare_group_sort.name
        return persisted

    def apply_and_persist(self, raw: dict[str, object]) -> list[str]:
        """Validate *raw* field values, apply them in-memory, and persist to disk.

        *raw* maps config-key → value, where:
          - bool fields supply a Python ``bool`` directly (e.g. from a checkbox)
          - all other fields supply a ``str`` that will be coerced to the
            registered type (see ``DIALOG_FIELDS``)

        Returns a list of validation-error strings.  When the list is non-empty
        nothing has been changed — neither in-memory nor on disk.
        """
        errors: list[str] = []
        typed: dict[str, object] = {}
        for key, value in raw.items():
            if key not in self.DIALOG_FIELDS:
                logger.warning(_("apply_and_persist: unknown key {0!r} ignored").format(key))
                continue
            expected = self.DIALOG_FIELDS[key]
            if expected is bool:
                typed[key] = bool(value)
            elif expected is None:
                # Nullable str: empty string → Python None
                s = str(value).strip()
                typed[key] = s if s else None
            elif expected is str:
                typed[key] = str(value).strip()
            else:
                try:
                    typed[key] = expected(str(value).strip())  # type: ignore[call-arg]
                except (ValueError, TypeError):
                    name = getattr(expected, "__name__", str(expected))
                    errors.append(f"{key}: expected {name}, got {str(value)!r}")
        if errors:
            return errors
        for key, val in typed.items():
            self.dict[key] = val
            setattr(self, key, val)
        self.persist()
        return []

    def persist(self):
        """Write current config values back to the active config file.

        Uses a write-then-rename swap so a crash mid-write never leaves the
        config file in a partially-written state.
        """
        config_dict = self._build_persisted_config_dict()
        tmp_path = self.config_path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(config_dict, f, ensure_ascii=False, indent=2)
            with open(tmp_path, "r", encoding="utf-8") as f:
                json.load(f)  # verify readable before replacing original
            os.replace(tmp_path, self.config_path)
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise
        self.dict = config_dict

    def set_image_classifier_models(self, model_details_list):
        if not isinstance(model_details_list, list):
            raise TypeError("model_details_list must be a list")
        self.image_classifier_models = model_details_list
        self.persist()

    def set_audio_classifier_models(self, model_details_list):
        if not isinstance(model_details_list, list):
            raise TypeError("model_details_list must be a list")
        self.audio_classifier_models = model_details_list
        self.persist()

    def next_text_embedding_search_preset(self):
        self.text_embedding_search_preset_index += 1
        if self.text_embedding_search_preset_index >= len(self.text_embedding_search_presets):
            self.text_embedding_search_preset_index = 0
        if self.text_embedding_search_preset_index >= len(self.text_embedding_search_presets):
            return None
        else:
            return self.text_embedding_search_presets[self.text_embedding_search_preset_index]


    def print_config_settings(self):
        logger.info("Settings active:")
        extra_text = ": False - NO toasts will be shown!" if not self.show_toasts else ""
        logger.info(f" - Show toasts{extra_text}")
        if self.delete_instantly:
            logger.info(f" - Files will be deleted instantly, not sent to trash")
        if self.trash_folder:
            logger.info(f" - Trash folder: {self.trash_folder}")
        if self.escape_backslash_filepaths:
            logger.info(f" - Escape backslashes in filepaths when copying")
        if self.fill_canvas:
            logger.info(f" - Expand images to fill canvas")
        if self.browse_recursive:
            logger.info(f" - Recursive file browsing")
        if self.sd_prompt_reader_loc is not None:
            logger.info(f" - Using stable diffusion prompt reader path at {self.sd_prompt_reader_loc}")
        else:
            logger.info(f" - Stable diffusion prompt reader location is not set or invalid.")
        if self.gimp_exe_loc:
            logger.info(f" - Using GIMP installation: {self.gimp_exe_loc}")
        else:
            logger.info(f" - GIMP integration: Not found")
        logger.info(f" - Max files per compare: {self.file_counter_limit}")

    def _rebuild_file_types(self) -> None:
        """Merge enabled category extension lists into ``file_types`` (browse)."""
        self.file_types = list(self.image_types) if self.enable_images else []
        if self.enable_videos:
            self.file_types.extend(list(self.video_types))
        if getattr(self, "enable_audio", False):
            self.file_types.extend(list(getattr(self, "audio_types", [])))
        if self.enable_gifs:
            self.file_types.append(".gif")
        if self.enable_pdfs:
            self.file_types.append(".pdf")
        if self.enable_epubs:
            self.file_types.append(".epub")
        if self.enable_svgs:
            self.file_types.append(".svg")
        if self.enable_html:
            self.file_types.extend([".html", ".htm"])

    def toggle_video_mode(self):
        self.enable_videos = not self.enable_videos
        self._rebuild_file_types()
        return self.enable_videos


config = Config()


class FileCheckConfig:
    interval_seconds = config.file_check_interval_seconds

    def __init__(self, window_id):
        self.window_id = window_id
        self.registry_id = f"{window_id}_file_check"
        self.is_running = False
        running_tasks_registry.add(self.registry_id, FileCheckConfig.interval_seconds, f"File Check (window {self.window_id})")

    def toggle_filecheck(self):
        self.is_running = not self.is_running
        if self.is_running:
            running_tasks_registry.add(self.registry_id, FileCheckConfig.interval_seconds, f"File Check (window {self.window_id})")
        else:
            running_tasks_registry.remove(self.registry_id)

    def end_filecheck(self):
        self.is_running = False
        running_tasks_registry.remove(self.registry_id)


class SlideshowConfig:
    """Two modes: a timed slideshow and a slideshow that shows newly added media only."""

    interval_seconds = config.slideshow_interval_seconds

    def __init__(self, window_id):
        self.window_id = window_id
        self.registry_id = f"{window_id}_slideshow"
        self.slideshow_running = False
        self.show_new_media = False

    def toggle_slideshow(self):
        if self.show_new_media:
            self.show_new_media = False
            running_tasks_registry.remove(self.registry_id)
        elif self.slideshow_running:
            self.show_new_media = True
            self.slideshow_running = False
        else:
            self.slideshow_running = True
            running_tasks_registry.add(self.registry_id, SlideshowConfig.interval_seconds, f"Slideshow (window {self.window_id})")

    def end_slideshows(self):
        if self.slideshow_running or self.show_new_media:
            self.slideshow_running = False
            self.show_new_media = False
            running_tasks_registry.remove(self.registry_id)
            return True
        return False


class StoreCacheConfig:
    """Periodic task to persist application cache. Runs only on the main window (window_id == 0)."""
    interval_seconds = 300

    def __init__(self, window_id: int):
        self.window_id = window_id
        self.registry_id = "0_store_cache"
        self.is_main = window_id == 0
        if self.is_main:
            running_tasks_registry.add(
                self.registry_id,
                StoreCacheConfig.interval_seconds,
                "Store application cache",
            )

    def end_store_cache(self) -> None:
        if self.is_main:
            running_tasks_registry.remove(self.registry_id)
