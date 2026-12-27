from enum import Enum

from Weidr.utils.legacy_enum_labels import LEGACY_ENUM_LABELS
from Weidr.utils.translations import _


class AppInfo:
    SERVICE_NAME = "MyPersonalApplicationsService"
    APP_IDENTIFIER = "weidr"
    # Prior identifiers, kept so existing users' encrypted caches can still be
    # decrypted and migrated forward. Do not remove entries here just because
    # they look stale - the credentials under them may still be the only copy
    # of a user's decryption key.
    LEGACY_APP_IDENTIFIERS = ["simple_image_compare"]


def _member_from_legacy_label(enum_cls, label):
    """The member of *enum_cls* once stored as *label* in some locale, or None."""
    for name, labels in LEGACY_ENUM_LABELS[enum_cls.__name__].items():
        if label in labels:
            return enum_cls[name]
    return None


def _member_from_text(enum_cls, text):
    """The member of *enum_cls* that *text* names, or None.

    Accepts a member, its name (the stored form), its label in the current
    locale, its value, and a label stored under any locale by older versions.
    """
    if isinstance(text, enum_cls):
        return text
    if text in enum_cls.__members__:
        return enum_cls[text]
    for member in enum_cls:
        if text == member.get_text() or text == member.value:
            return member
    return _member_from_legacy_label(enum_cls, text)


# The values of Mode, CompareMode, SortBy and Sort are fixed English text and
# are never translated: equal translations would merge two members into one, and
# pickled members are looked up by value. Display them with get_text() or str(),
# and store them by name.
class Mode(Enum):
    BROWSE = "Browsing Mode"
    SEARCH = "Searching Mode"
    GROUP = "Group Comparison Mode"
    DUPLICATES = "Duplicate Detection Mode"
    GROUP_COMPLEMENT = "Group Complement Mode"

    def get_text(self):
        if self == Mode.BROWSE:
            return _("Browsing Mode")
        elif self == Mode.SEARCH:
            return _("Searching Mode")
        elif self == Mode.GROUP:
            return _("Group Comparison Mode")
        elif self == Mode.DUPLICATES:
            return _("Duplicate Detection Mode")
        elif self == Mode.GROUP_COMPLEMENT:
            return _("Group Complement Mode")
        raise Exception("Unhandled Mode text: " + self.name)

    def __str__(self):
        return self.get_text()


class CompareMode(Enum):
    COLOR_MATCHING = "Color Matching"
    CLIP_EMBEDDING = "CLIP Embedding"
    SIGLIP_EMBEDDING = "SigLIP Embedding"
    FLAVA_EMBEDDING = "FLAVA Embedding"
    ALIGN_EMBEDDING = "ALIGN Embedding"
    XVLM_EMBEDDING = "X-VLM Embedding"
    LAION_EMBEDDING = "LAION Embedding"
    EVA_CLIP_EMBEDDING = "EVA CLIP Embedding"
    METACLIP_EMBEDDING = "MetaCLIP Embedding"
    VJEPA2_EMBEDDING = "V-JEPA 2 Embedding"
    FACE_EMBEDDING = "Face Embedding"
    PROMPTS = "Prompts"
    PROMPTS_EXACT = "Prompts (Exact Match)"
    SIZE = "Size"
    MODELS = "Models"
    COLOR_HISTOGRAM = "Color Histogram"
    AUDIO_CLAP_EMBEDDING = "CLAP Audio Embedding"

    @classmethod
    def _missing_(cls, value):
        # Checkpoints pickled by older versions hold the translated label.
        return _member_from_legacy_label(cls, value)

    def get_text(self):
        if self == CompareMode.COLOR_MATCHING:
            return _("Color Matching")
        elif self == CompareMode.CLIP_EMBEDDING:
            return _("CLIP Embedding")
        elif self == CompareMode.SIGLIP_EMBEDDING:
            return _("SigLIP Embedding")
        elif self == CompareMode.FLAVA_EMBEDDING:
            return _("FLAVA Embedding")
        elif self == CompareMode.ALIGN_EMBEDDING:
            return _("ALIGN Embedding")
        elif self == CompareMode.XVLM_EMBEDDING:
            return _("X-VLM Embedding")
        elif self == CompareMode.LAION_EMBEDDING:
            return _("LAION Embedding")
        elif self == CompareMode.EVA_CLIP_EMBEDDING:
            return _("EVA CLIP Embedding")
        elif self == CompareMode.METACLIP_EMBEDDING:
            return _("MetaCLIP Embedding")
        elif self == CompareMode.VJEPA2_EMBEDDING:
            return _("V-JEPA 2 Embedding")
        elif self == CompareMode.FACE_EMBEDDING:
            return _("Face Embedding")
        elif self == CompareMode.PROMPTS:
            return _("Prompts")
        elif self == CompareMode.PROMPTS_EXACT:
            return _("Prompts (Exact Match)")
        elif self == CompareMode.SIZE:
            return _("Size")
        elif self == CompareMode.MODELS:
            return _("Models")
        elif self == CompareMode.COLOR_HISTOGRAM:
            return _("Color Histogram")
        elif self == CompareMode.AUDIO_CLAP_EMBEDDING:
            return _("CLAP Audio Embedding")
        raise Exception("Unhandled Compare Mode text: " + self.name)

    def __str__(self):
        return self.get_text()

    @staticmethod
    def get(name):
        mode = _member_from_text(CompareMode, name)
        if mode is not None:
            return mode
        raise Exception(f"Not a valid compare mode: {name}")

    @staticmethod
    def get_translated_names():
        return [value.get_text() for key, value in CompareMode.__members__.items()]

    def threshold_str(self):
        if self == CompareMode.COLOR_MATCHING:
            return _("Color diff threshold")
        if self.is_embedding():
            return _("Embedding similarity threshold")
        elif self == CompareMode.PROMPTS_EXACT:
            return _("Prompts similarity threshold")
        elif self == CompareMode.SIZE:
            return _("Size tolerance")
        elif self == CompareMode.MODELS:
            return _("Model similarity threshold")
        elif self == CompareMode.COLOR_HISTOGRAM:
            return _("Histogram distance threshold")
        raise Exception("Unhandled Compare Mode text: " + self.name)

    def threshold_vals(self):
        if self == CompareMode.COLOR_MATCHING:
            return [str(i) for i in list(range(31))]
        if self == CompareMode.COLOR_HISTOGRAM:
            return [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
        if self.is_embedding():
            return [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.98, 0.99]
        elif self == CompareMode.PROMPTS_EXACT:
            # PROMPTS_EXACT uses similarity thresholds similar to embedding modes
            return [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.98, 0.99]
        elif self == CompareMode.SIZE:
            return [str(i) for i in list(range(0, 201, 10))]  # 0-200 pixel tolerance
        elif self == CompareMode.MODELS:
            return [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
        # Default fallback for any unhandled modes
        return [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.98, 0.99]

    def is_embedding(self):
        return (self != CompareMode.COLOR_MATCHING and
                self != CompareMode.COLOR_HISTOGRAM and
                self != CompareMode.SIZE and
                self != CompareMode.MODELS and
                self != CompareMode.PROMPTS_EXACT)

    @staticmethod
    def embedding_modes():
        return [mode for mode in CompareMode if mode.is_embedding()]

    @staticmethod
    def text_search_modes():
        return [mode for mode in CompareMode if mode != CompareMode.SIZE
                and mode != CompareMode.COLOR_MATCHING
                and mode != CompareMode.COLOR_HISTOGRAM]


class SortBy(Enum):
    NAME = "Name"
    FULL_PATH = "Full Path"
    CREATION_TIME = "Creation Time"
    MODIFY_TIME = "Modify Time"
    TYPE = "Type"
    SIZE = "Size"
    NAME_LENGTH = "Name Length"
    RELATED_IMAGE = "Related Image"
    RANDOMIZE = "Random"
    IMAGE_PIXELS = "Image Pixels"
    IMAGE_HEIGHT = "Image Height"
    IMAGE_WIDTH = "Image Width"
    SUFFIX = "Suffix"

    def get_text(self):
        if self == SortBy.NAME:
            return _("Name")
        elif self == SortBy.FULL_PATH:
            return _("Full Path")
        elif self == SortBy.CREATION_TIME:
            return _("Creation Time")
        elif self == SortBy.MODIFY_TIME:
            return _("Modify Time")
        elif self == SortBy.TYPE:
            return _("Type")
        elif self == SortBy.SIZE:
            return _("Size")
        elif self == SortBy.NAME_LENGTH:
            return _("Name Length")
        elif self == SortBy.RELATED_IMAGE:
            return _("Related Image")
        elif self == SortBy.RANDOMIZE:
            return _("Random")
        elif self == SortBy.IMAGE_PIXELS:
            return _("Image Pixels")
        elif self == SortBy.IMAGE_HEIGHT:
            return _("Image Height")
        elif self == SortBy.IMAGE_WIDTH:
            return _("Image Width")
        elif self == SortBy.SUFFIX:
            return _("Suffix")
        raise Exception("Unhandled Sort By text: " + self.name)

    def __str__(self):
        return self.get_text()

    @staticmethod
    def get(name):
        sort_by = _member_from_text(SortBy, name)
        if sort_by is not None:
            return sort_by
        raise Exception(f"Not a valid sort by: {name}")

    @staticmethod
    def members():
        return [value.get_text() for key, value in SortBy.__members__.items()]


class Sort(Enum):
    ASC = "ascending"
    DESC = "descending"
    RANDOM = "random"

    def get_text(self):
        if self == Sort.ASC:
            return _("ascending")
        elif self == Sort.DESC:
            return _("descending")
        elif self == Sort.RANDOM:
            return _("random")
        raise Exception("Unhandled Sort text: " + self.name)

    def __str__(self):
        return self.get_text()

    @staticmethod
    def get(name):
        sort = _member_from_text(Sort, name)
        if sort is not None:
            return sort
        raise Exception(f"Not a valid sort direction: {name}")

    @classmethod
    def non_random_options(cls):
        return [s for s in cls if s != Sort.RANDOM]


class HfHubModelTask(Enum):
    """HF Hub ``pipeline_tag``-style task filters offered in the Model Manager's search tab.

    Originally visual-media-only; expanded to include audio tasks so the Hub
    can be searched for audio-classification models the same way image
    classification search already worked.
    """
    ALL_TASKS = ""
    TEXT_TO_IMAGE = "text-to-image"
    IMAGE_TO_IMAGE = "image-to-image"
    IMAGE_TO_TEXT = "image-to-text"
    IMAGE_CLASSIFICATION = "image-classification"
    ZERO_SHOT_IMAGE_CLASSIFICATION = "zero-shot-image-classification"
    OBJECT_DETECTION = "object-detection"
    IMAGE_SEGMENTATION = "image-segmentation"
    DEPTH_ESTIMATION = "depth-estimation"
    VISUAL_QUESTION_ANSWERING = "visual-question-answering"
    VIDEO_CLASSIFICATION = "video-classification"
    TEXT_TO_VIDEO = "text-to-video"
    IMAGE_FEATURE_EXTRACTION = "image-feature-extraction"
    AUDIO_CLASSIFICATION = "audio-classification"
    ZERO_SHOT_AUDIO_CLASSIFICATION = "zero-shot-audio-classification"

    def __str__(self):
        return self.value

    def display(self):
        return {
            HfHubModelTask.ALL_TASKS: _("All tasks"),
            HfHubModelTask.TEXT_TO_IMAGE: _("Text to Image"),
            HfHubModelTask.IMAGE_TO_IMAGE: _("Image to Image"),
            HfHubModelTask.IMAGE_TO_TEXT: _("Image to Text"),
            HfHubModelTask.IMAGE_CLASSIFICATION: _("Image Classification"),
            HfHubModelTask.ZERO_SHOT_IMAGE_CLASSIFICATION: _("Zero-shot Image Classification"),
            HfHubModelTask.OBJECT_DETECTION: _("Object Detection"),
            HfHubModelTask.IMAGE_SEGMENTATION: _("Image Segmentation"),
            HfHubModelTask.DEPTH_ESTIMATION: _("Depth Estimation"),
            HfHubModelTask.VISUAL_QUESTION_ANSWERING: _("Visual Question Answering"),
            HfHubModelTask.VIDEO_CLASSIFICATION: _("Video Classification"),
            HfHubModelTask.TEXT_TO_VIDEO: _("Text to Video"),
            HfHubModelTask.IMAGE_FEATURE_EXTRACTION: _("Image Feature Extraction"),
            HfHubModelTask.AUDIO_CLASSIFICATION: _("Audio Classification"),
            HfHubModelTask.ZERO_SHOT_AUDIO_CLASSIFICATION: _("Zero-shot Audio Classification"),
        }[self]

    @classmethod
    def display_values(cls):
        return [item.display() for item in cls]

    @staticmethod
    def get(name):
        for key, value in HfHubModelTask.__members__.items():
            if key == name or value.value == name or value.display() == name:
                return value
        raise Exception(f"Not a valid HF Hub model task: {name}")

    @staticmethod
    def api_values():
        return [item.value for item in HfHubModelTask if item != HfHubModelTask.ALL_TASKS]


class HfHubSortOption(Enum):
    DOWNLOADS = "downloads"
    LIKES = "likes"
    LAST_MODIFIED = "lastModified"
    CREATED_AT = "createdAt"
    TRENDING_SCORE = "trendingScore"

    def __str__(self):
        return self.value

    def display(self):
        return {
            HfHubSortOption.DOWNLOADS: _("Downloads"),
            HfHubSortOption.LIKES: _("Likes"),
            HfHubSortOption.LAST_MODIFIED: _("Last Modified"),
            HfHubSortOption.CREATED_AT: _("Created At"),
            HfHubSortOption.TRENDING_SCORE: _("Trending Score"),
        }[self]

    @classmethod
    def display_values(cls):
        return [item.display() for item in cls]

    @staticmethod
    def get(name):
        for key, value in HfHubSortOption.__members__.items():
            if key == name or value.value == name or value.display() == name:
                return value
        raise Exception(f"Not a valid HF Hub sort option: {name}")


class HfHubSortDirection(Enum):
    DESCENDING = -1
    ASCENDING = 1

    def __str__(self):
        return str(self.value)

    def display(self):
        return {
            HfHubSortDirection.DESCENDING: _("Descending"),
            HfHubSortDirection.ASCENDING: _("Ascending"),
        }[self]

    @classmethod
    def display_values(cls):
        return [item.display() for item in cls]

    @staticmethod
    def get(name):
        for key, value in HfHubSortDirection.__members__.items():
            if key == name or str(value.value) == str(name) or value.display() == name:
                return value
        raise Exception(f"Not a valid HF Hub sort direction: {name}")


class ImageGenerationType(Enum):
    REDO_PROMPT = "redo_prompt"
    TAKE_PROMPT = "take_prompt"
    CONTROL_NET = "control_net"
    IP_ADAPTER = "ip_adapter"
    RENOISER = "renoiser"
    IMG2IMG = "img2img"
    IMAGE_EDIT = "image_edit"
    LAST_SETTINGS = "last_settings"
    CANCEL = "cancel"
    REVERT_TO_SIMPLE_GEN = "revert_to_simple_gen"

    def __str__(self):
        return self.value

    def get_text(self):
        if self == ImageGenerationType.REDO_PROMPT:
            return _("Redo Prompt")
        elif self == ImageGenerationType.TAKE_PROMPT:
            return _("Take Prompt")
        elif self == ImageGenerationType.CONTROL_NET:
            return _("Control Net")
        elif self == ImageGenerationType.IP_ADAPTER:
            return _("IP Adapter")
        elif self == ImageGenerationType.RENOISER:
            return _("Renoiser")
        elif self == ImageGenerationType.IMG2IMG:
            return _("Image to Image")
        elif self == ImageGenerationType.IMAGE_EDIT:
            return _("Image Edit")
        elif self == ImageGenerationType.LAST_SETTINGS:
            return _("Last Settings")
        elif self == ImageGenerationType.CANCEL:
            return _("Cancel")
        elif self == ImageGenerationType.REVERT_TO_SIMPLE_GEN:
            return _("Revert to Simple Generation")
        raise Exception("Unhandled image generation type text: " + str(self))

    @staticmethod
    def image_specific(mode: "ImageGenerationType") -> "ImageGenerationType":
        """*mode* if it's one of the four image-specific modes, else CONTROL_NET."""
        if mode in (
            ImageGenerationType.REDO_PROMPT,
            ImageGenerationType.TAKE_PROMPT,
            ImageGenerationType.CONTROL_NET,
            ImageGenerationType.IP_ADAPTER,
        ):
            return mode
        return ImageGenerationType.CONTROL_NET

    @staticmethod
    def get(name):
        if isinstance(name, ImageGenerationType):
            return name

        for key, value in ImageGenerationType.__members__.items():
            if value.name == name or value.value == name or value.get_text() == name:
                return value
        raise Exception(f"Not a valid image generation mode: {name}")

    @staticmethod
    def members():
        return [value.name for key, value in ImageGenerationType.__members__.items()]

    @staticmethod
    def translated_members():
        return [value.get_text() for key, value in ImageGenerationType.__members__.items()]


class Direction(Enum):
    FORWARD = "forward"
    BACKWARD = "back"

    def get_correction(self, backward_value=0):
        return backward_value if self == Direction.BACKWARD else -1


class ViewMode(Enum):
    FULL = "full"        # single MediaFrame (default)
    MASONRY = "masonry"  # thumbnail grid browser


class CompareMediaType(Enum):
    """Enumeration of supported media types for comparison."""
    IMAGE = "image"
    GIF = "gif"
    VIDEO = "video"
    PDF = "pdf"
    EPUB = "epub"
    SVG = "svg"
    HTML = "html"
    AUDIO = "audio"
    #: Path missing/invalid, or extension matches a disabled media category (see :func:`~Weidr.utils.media_utils.get_media_type_for_path`).
    UNCONFIGURED = "unconfigured"

    def get_translation(self):
        """Get the translated string for this media type."""
        if self == CompareMediaType.IMAGE:
            return _("Image")
        elif self == CompareMediaType.GIF:
            return _("GIF")
        elif self == CompareMediaType.VIDEO:
            return _("Video")
        elif self == CompareMediaType.PDF:
            return _("PDF")
        elif self == CompareMediaType.EPUB:
            return _("ePub")
        elif self == CompareMediaType.SVG:
            return _("SVG")
        elif self == CompareMediaType.HTML:
            return _("HTML")
        elif self == CompareMediaType.AUDIO:
            return _("Audio")
        elif self == CompareMediaType.UNCONFIGURED:
            return _("Unconfigured")
        raise Exception("Unhandled media type translation: " + str(self))

    def is_video(self) -> bool:
        return self == CompareMediaType.VIDEO

    def is_audio(self) -> bool:
        return self == CompareMediaType.AUDIO

    def is_non_video(self) -> bool:
        """True for any type other than :data:`VIDEO` (includes :data:`UNCONFIGURED`)."""
        return self != CompareMediaType.VIDEO

    def is_gif(self) -> bool:
        return self == CompareMediaType.GIF

    def is_image(self) -> bool:
        """True only for :data:`IMAGE` (static raster, not GIF/SVG/PDF/video)."""
        return self == CompareMediaType.IMAGE

    def is_unconfigured(self) -> bool:
        """True when the path is invalid or the matching media type is disabled in config."""
        return self == CompareMediaType.UNCONFIGURED

    def supports_raster_image_details(self) -> bool:
        """True when the details dialog can use FrameCache + PIL / prompt extraction (not video or unconfigured)."""
        return self not in (
            CompareMediaType.VIDEO,
            CompareMediaType.AUDIO,
            CompareMediaType.UNCONFIGURED,
        )

    def is_interactive_crop_supported(self) -> bool:
        """True for types that support interactive crop (image, GIF, video, PDF, ePub, SVG)."""
        return self not in (
            CompareMediaType.AUDIO,
            CompareMediaType.HTML,
            CompareMediaType.UNCONFIGURED,
        )

    def is_freeform_selection_supported(self) -> bool:
        """True for types that support freeform (click-to-add-points polygon)
        box / background-box selection (image, GIF, PDF, ePub, SVG). Video is
        rectangle-selection only for now."""
        return self.is_interactive_crop_supported() and not self.is_video()

    def supports_embedding_capture(self) -> bool:
        """True for types Weidr.compare.embedding_capture.compute_media_embedding can
        produce an embedding for (image, GIF, video, PDF, ePub, SVG) -- gates the
        "Add Current Media to Embedding Seed Library" context-menu action."""
        return self not in (
            CompareMediaType.AUDIO,
            CompareMediaType.HTML,
            CompareMediaType.UNCONFIGURED,
        )


# UI-friendly alias (same members and methods as :class:`CompareMediaType`).
MediaType = CompareMediaType


class FileActionKind(Enum):
    """The kind of a persisted file action history entry."""
    MOVE = "move"
    COPY = "copy"
    DELETE = "delete"
    IMAGE_OP = "image_op"
    RENAME = "rename"


class ActionType(Enum):
    """Enumeration of supported action types."""
    MOVE_FILE = "move_file"
    COPY_FILE = "copy_file"
    REMOVE_FILE = "remove_file"
    MARK_FILE = "mark_file"
    UNMARK_FILE = "unmark_file"
    SEARCH_FILE = "search_file"
    COMPARE_FILES = "compare_files"
    GENERATE_IMAGE = "generate_image"
    CHANGE_DIRECTORY = "change_directory"
    SYSTEM = "system"  # For general system notifications

    def get_translation(self):
        """Get the translated string for this action type."""
        if self == ActionType.MOVE_FILE:
            return _("Moved files")
        elif self == ActionType.COPY_FILE:
            return _("Copied files")
        elif self == ActionType.REMOVE_FILE:
            return _("Removed files")
        elif self == ActionType.MARK_FILE:
            return _("Marked files")
        elif self == ActionType.UNMARK_FILE:
            return _("Unmarked files")
        elif self == ActionType.SEARCH_FILE:
            return _("Searched files")
        elif self == ActionType.COMPARE_FILES:
            return _("Compared files")
        elif self == ActionType.GENERATE_IMAGE:
            return _("Generated images")
        elif self == ActionType.CHANGE_DIRECTORY:
            return _("Changed directory")
        elif self == ActionType.SYSTEM:
            return _("System")
        raise Exception("Unhandled action type translation: " + str(self))


class ClassifierActionClass(Enum):
    """Classifier item type: classifier action or prevalidation."""
    CLASSIFIER_ACTION = "classifier_action"
    PREVALIDATION = "prevalidation"

    def get_display_value(self):
        """Return the translated display string for this type."""
        if self == ClassifierActionClass.CLASSIFIER_ACTION:
            return _("Classifier Action")
        elif self == ClassifierActionClass.PREVALIDATION:
            return _("Prevalidation")
        raise Exception("Unhandled ClassifierActionClass: " + str(self))

    @staticmethod
    def from_key(key):
        """Get enum from string key ('classifier_action' or 'prevalidation')."""
        if isinstance(key, ClassifierActionClass):
            return key
        key = (key or "").strip().lower()
        if key in ("classifier_action", "classifier action"):
            return ClassifierActionClass.CLASSIFIER_ACTION
        if key == "prevalidation":
            return ClassifierActionClass.PREVALIDATION
        raise ValueError(f"Unknown ClassifierActionClass key: {key!r}")

    @staticmethod
    def from_display_value(display_value):
        """Get enum from translated display string."""
        if isinstance(display_value, ClassifierActionClass):
            return display_value
        display_value = (display_value or "").strip()
        for member in ClassifierActionClass:
            if member.get_display_value() == display_value:
                return member
        raise ValueError(f"Unknown ClassifierActionClass display value: {display_value!r}")



class ClassifierActionType(Enum):
    SKIP = "SKIP"
    HIDE = "HIDE"
    NOTIFY = "NOTIFY"
    MOVE = "MOVE"
    COPY = "COPY"
    DELETE = "DELETE"
    ADD_MARK = "ADD_MARK"
    BLUR = "BLUR"
    GENERATE = "GENERATE"
    SCRAMBLE = "SCRAMBLE"
    ROTATE = "ROTATE"

    def is_cache_type(self):
        # If the action is not one of these types, it should have been moved out of the directory.
        return (self == ClassifierActionType.HIDE or self == ClassifierActionType.NOTIFY
            or self == ClassifierActionType.SKIP or self == ClassifierActionType.ADD_MARK
            or self == ClassifierActionType.BLUR or self == ClassifierActionType.GENERATE
            or self == ClassifierActionType.SCRAMBLE or self == ClassifierActionType.ROTATE)

    def requires_target_directory(self) -> bool:
        """True for MOVE and COPY — actions that need a target directory modifier."""
        return self in (ClassifierActionType.MOVE, ClassifierActionType.COPY)

    def get_translation(self):
        if self == ClassifierActionType.HIDE:
            return _("Hide")
        elif self == ClassifierActionType.NOTIFY:
            return _("Notify")
        elif self == ClassifierActionType.SKIP:
            return _("Skip")
        elif self == ClassifierActionType.MOVE:
            return _("Move")
        elif self == ClassifierActionType.COPY:
            return _("Copy")
        elif self == ClassifierActionType.DELETE:
            return _("Delete")
        elif self == ClassifierActionType.ADD_MARK:
            return _("Add Mark")
        elif self == ClassifierActionType.BLUR:
            return _("Blur")
        elif self == ClassifierActionType.GENERATE:
            return _("Generate")
        elif self == ClassifierActionType.SCRAMBLE:
            return _("Scramble")
        elif self == ClassifierActionType.ROTATE:
            return _("Rotate")
        raise Exception("Classifier action translation not found: " + str(self))

    @staticmethod
    def get_action(action_name):
        for name, value in ClassifierActionType.__members__.items():
            if action_name.upper() == name.upper() or action_name == value.get_translation():
                return value
        raise Exception("Invalid classifier action: " + action_name)


class ProtectedActions(Enum):
    """Enumeration of actions that can be password protected."""
    OPEN_APPLICATION = "start_application"
    RUN_COMPARES = "run_compares"
    RUN_SEARCH = "run_search"
    RUN_SEARCH_PRESET = "run_search_preset"
    VIEW_MEDIA_DETAILS = "view_media_details"
    VIEW_RECENT_DIRECTORIES = "view_recent_directories"
    VIEW_FILE_ACTIONS = "view_file_actions"
    RUN_FILE_ACTIONS = "run_file_actions"
    EDIT_PREVALIDATIONS = "edit_prevalidations"
    RUN_PREVALIDATIONS = "run_prevalidations"
    RUN_IMAGE_GENERATION = "run_image_generation"
    RUN_REFACDIR = "run_refacdir"
    DELETE_MEDIA = "delete_media"
    CONFIGURE_MEDIA_TYPES = "configure_media_types"
    SET_HOTKEY_ACTIONS = "set_hotkey_actions"
    ACCESS_ADMIN = "access_admin"
    
    @staticmethod
    def get_action(action_name: str):
        """Get the ProtectedActions enum value for a given action name."""
        try:
            return ProtectedActions(action_name.lower().replace(" ", "_"))
        except ValueError:
            return None

    def get_description(self):
        """Get the user-friendly description for this action."""
        descriptions = {
            ProtectedActions.OPEN_APPLICATION: _("Start Application"),
            ProtectedActions.RUN_COMPARES: _("Run Compares"),
            ProtectedActions.RUN_SEARCH: _("Run Search"),
            ProtectedActions.RUN_SEARCH_PRESET: _("Run Search Preset"),
            ProtectedActions.VIEW_MEDIA_DETAILS: _("View Media Details"),
            ProtectedActions.VIEW_RECENT_DIRECTORIES: _("View Recent Directories"),
            ProtectedActions.VIEW_FILE_ACTIONS: _("View File Actions"),
            ProtectedActions.RUN_FILE_ACTIONS: _("Run File Actions"),
            ProtectedActions.EDIT_PREVALIDATIONS: _("Edit Prevalidations"),
            ProtectedActions.RUN_PREVALIDATIONS: _("Run Prevalidations"),
            ProtectedActions.RUN_IMAGE_GENERATION: _("Run Image Generation"),
            ProtectedActions.RUN_REFACDIR: _("Run RefacDir"),
            ProtectedActions.DELETE_MEDIA: _("Delete Media"),
            ProtectedActions.CONFIGURE_MEDIA_TYPES: _("Configure Media Types"),
            ProtectedActions.SET_HOTKEY_ACTIONS: _("Set Hotkey Actions"),
            ProtectedActions.ACCESS_ADMIN: _("Access Password Administration")
        }
        return descriptions.get(self, self.value)
