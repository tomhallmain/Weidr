import hashlib
import os
from copy import deepcopy
from typing import TYPE_CHECKING, Iterable, List, Optional

from Weidr.utils.config import config
from Weidr.utils.constants import CompareMode, Mode

if TYPE_CHECKING:
    from Weidr.compare.compare_filters import CompareFilter


def file_list_signature(files: Iterable[str]) -> str:
    """Short stable hash of a set of files, independent of their order."""
    keys = sorted({os.path.normcase(os.path.abspath(f)) for f in files})
    return hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()[:12]


class CompareArgs:
    def __init__(self, base_dir=".", listener=None, mode=Mode.GROUP, compare_mode=CompareMode.CLIP_EMBEDDING,
                 recursive=True, searching_image=False, search_media_path=None, search_text=None, search_text_negative=None,
                 find_duplicates=False, counter_limit=config.file_counter_limit, compare_threshold=config.embedding_similarity_threshold,
                 file_filter=None, overwrite=False, store_checkpoints=config.store_checkpoints,
                 use_matrix_comparison=True, app_actions=None):
        self.base_dir = base_dir
        self.listener = listener
        self.mode = mode
        self.compare_mode = compare_mode
        self.recursive = recursive
        self.searching_image = searching_image
        self.search_media_path = search_media_path
        self.negative_search_media_path = None
        self.search_text = search_text
        self.search_text_negative = search_text_negative
        self.find_duplicates = find_duplicates
        self.counter_limit = counter_limit
        self.threshold = compare_threshold
        self.file_filter = file_filter
        self.overwrite = overwrite
        self.store_checkpoints = store_checkpoints
        self.include_videos = config.enable_videos
        self.include_gifs = config.enable_gifs
        self.include_pdfs = config.enable_pdfs
        self.include_epubs = config.enable_epubs
        self.match_dims = False
        self.verbose = True
        self.use_matrix_comparison = use_matrix_comparison
        self.app_actions = app_actions
        self.data_filter: Optional['CompareFilter'] = None
        self.file_list: list[str] = []
        # The list setup (file_list_settings.list_state) file_list came from,
        # when a window browses a list opened from a list file.
        self.file_list_setup: Optional[dict] = None
        # Embedding-seed-library search inputs -- already-computed vectors
        # appended alongside whatever positive_embeddings/negative_embeddings
        # search_multimodal() builds from search_media_path/search_text, so a
        # seed search composes with an ordinary path/text search rather than
        # replacing it.
        self.positive_seed_vectors: Optional[list] = None
        self.negative_seed_vectors: Optional[list] = None
        # Overrides config.search_only_return_closest for this run when set:
        # a search then returns only the files within the threshold rather
        # than a ranking of all of them.
        self.search_only_return_closest: Optional[bool] = None

    def not_searching(self):
        def _empty(v):
            if v is None:
                return True
            if isinstance(v, str):
                return v.strip() == ""
            return True  # e.g. dict or other type treated as "no search"
        return (_empty(self.search_media_path) and _empty(self.search_text)
                and _empty(self.search_text_negative) and _empty(self.negative_search_media_path)
                and not self.positive_seed_vectors and not self.negative_seed_vectors)

    def use_browsed_list(self, listed: Optional[List[str]],
                         setup: Optional[dict] = None) -> None:
        """Make *listed*, the files a window or session browses from a list,
        this compare's corpus, unless a corpus is set already. None: not
        browsing a list. *setup* is the list's list_state, if it has one."""
        if not self.file_list and listed:
            self.file_list = list(listed)
            self.file_list_setup = setup

    def _is_new_data_request_required(self, other):
        from Weidr.compare.compare_filters import filter_signature
        return (self.threshold != other.threshold
                or self._file_list_key() != other._file_list_key()
                or self.counter_limit != other.counter_limit
                or self.file_filter != other.file_filter
                or self.recursive != other.recursive
                or filter_signature(self.data_filter) != filter_signature(other.data_filter)
                or (not self.overwrite and other.overwrite))

    def _file_list_key(self) -> Optional[str]:
        return file_list_signature(self.file_list) if self.file_list else None

    def clone(self):
        clone = CompareArgs()
        for k, v in self.__dict__.items():
            if k not in ("listener", "app_actions"):
                clone.__dict__[k] = deepcopy(v)
        return clone
