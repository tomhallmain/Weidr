import os
from typing import Callable, List, Optional, Tuple

from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _
logger = get_logger("directory_profile")


# Events passed to change listeners as (event, profile, old_name).
PROFILE_ADDED = "added"
PROFILE_REMOVED = "removed"
PROFILE_RENAMED = "renamed"


class DirectoryProfile:
    """Represents a profile that groups directories and file lists together.

    ``file_lists`` holds paths of list files (the File List dialog's lists).
    A list is a member by its file path alone, whatever path column or row
    filter it is opened with; a moved or renamed list file is no longer one.

    Prevalidations and prevalidation pipelines hold a reference to their
    profile object and gate on it directly. Registry changes that can
    invalidate those references (add, remove, rename) go through the static
    methods here, which notify change listeners so the holders are rebound
    once per change and gating never looks a profile up by name. Edits to a
    profile's ``directories`` list keep the object, so they need no
    notification.
    """

    directory_profiles: List['DirectoryProfile'] = []
    _change_listeners: List[Callable] = []

    def __init__(self, name="", directories=None, file_lists=None):
        self.name = name  # Unique name to identify this profile
        self.directories = directories if directories is not None else []  # List of directory paths
        self.file_lists = file_lists if file_lists is not None else []  # List file paths
        # Set by remove_profile(); a holder still pointing here must not use it.
        self.removed = False
        self._normalized_key: Optional[Tuple[str, ...]] = None
        self._normalized_dirs: frozenset = frozenset()

    def __eq__(self, other):
        """Check equality based on name, directories and file lists
        (order-insensitive, duplicate-insensitive)."""
        if not isinstance(other, DirectoryProfile):
            return False
        return (self.name == other.name and set(self.directories) == set(other.directories)
                and set(self.file_lists) == set(other.file_lists))

    def __hash__(self):
        return hash((self.name, tuple(sorted(set(self.directories))),
                     tuple(sorted(set(self.file_lists)))))

    # ------------------------------------------------------------------
    # Directory matching
    # ------------------------------------------------------------------
    @staticmethod
    def normalize_directory(path: Optional[str]) -> str:
        """Comparison form of a directory path: separators, redundant parts,
        a trailing separator and (on Windows) case don't distinguish paths."""
        if not path:
            return ""
        return os.path.normcase(os.path.normpath(path))

    def _normalized_directories(self) -> frozenset:
        # The editor mutates ``directories`` in place, so the cache is keyed
        # on the list's contents.
        key = tuple(self.directories)
        if key != self._normalized_key:
            self._normalized_dirs = frozenset(
                DirectoryProfile.normalize_directory(d) for d in key if d
            )
            self._normalized_key = key
        return self._normalized_dirs

    def contains_normalized_directory(self, normalized_directory: str) -> bool:
        """Whether a path already passed through normalize_directory() is in
        this profile."""
        return bool(normalized_directory) and normalized_directory in self._normalized_directories()

    def contains_directory(self, directory: Optional[str]) -> bool:
        return self.contains_normalized_directory(DirectoryProfile.normalize_directory(directory))

    def index_of_directory(self, directory: Optional[str]) -> int:
        """Index of the entry naming the same directory as *directory*, or -1."""
        target = DirectoryProfile.normalize_directory(directory)
        if not target:
            return -1
        for i, d in enumerate(self.directories):
            if DirectoryProfile.normalize_directory(d) == target:
                return i
        return -1

    @staticmethod
    def dedupe_directories(directories: List[str]) -> List[str]:
        """*directories* without entries naming an earlier entry's directory."""
        seen = set()
        out = []
        for d in directories:
            key = DirectoryProfile.normalize_directory(d)
            if key and key in seen:
                continue
            seen.add(key)
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # File list matching
    # ------------------------------------------------------------------
    @staticmethod
    def normalize_list_path(path: Optional[str]) -> str:
        """Comparison form of a list file path (Weidr.files.file_list_source.path_key)."""
        if not path:
            return ""
        return os.path.normcase(os.path.normpath(os.path.abspath(path)))

    def contains_file_list(self, list_path: Optional[str]) -> bool:
        return self.index_of_file_list(list_path) >= 0

    def index_of_file_list(self, list_path: Optional[str]) -> int:
        """Index of the entry naming the same list file as *list_path*, or -1."""
        target = DirectoryProfile.normalize_list_path(list_path)
        if not target:
            return -1
        for i, entry in enumerate(self.file_lists):
            if DirectoryProfile.normalize_list_path(entry) == target:
                return i
        return -1

    @staticmethod
    def dedupe_file_lists(file_lists: List[str]) -> List[str]:
        """*file_lists* without empty entries and entries naming an earlier entry's file."""
        seen = set()
        out = []
        for entry in file_lists:
            key = DirectoryProfile.normalize_list_path(entry)
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(entry)
        return out

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self):
        """Serialize to dictionary for caching. ``file_lists`` is written only
        when there are any: the dict is part of the prevalidation policy
        signature, which must not change for profiles without lists."""
        d = {
            "name": self.name,
            "directories": self.directories,
        }
        if self.file_lists:
            d["file_lists"] = self.file_lists
        return d

    @staticmethod
    def from_dict(d):
        """Deserialize from dictionary; a profile stored without file lists has none."""
        file_lists = d.get("file_lists") or []
        return DirectoryProfile(
            name=d.get("name", ""),
            directories=DirectoryProfile.dedupe_directories(list(d.get("directories", []))),
            file_lists=DirectoryProfile.dedupe_file_lists(
                [f for f in file_lists if isinstance(f, str)] if isinstance(file_lists, list) else []),
        )

    # ------------------------------------------------------------------
    # Change notification
    # ------------------------------------------------------------------
    @staticmethod
    def add_change_listener(listener: Callable) -> None:
        """Register *listener(event, profile, old_name)*, called after a
        profile is added, removed or renamed."""
        if listener not in DirectoryProfile._change_listeners:
            DirectoryProfile._change_listeners.append(listener)

    @staticmethod
    def _notify(event: str, profile: 'DirectoryProfile', old_name: Optional[str] = None) -> None:
        for listener in list(DirectoryProfile._change_listeners):
            try:
                listener(event, profile, old_name)
            except Exception:
                logger.exception(_("Error updating references to profile {0}").format(profile.name))

    # ------------------------------------------------------------------
    # Registry
    # ------------------------------------------------------------------
    @staticmethod
    def resolve_reference(
        profile_name: Optional[str], held: Optional['DirectoryProfile']
    ) -> Tuple[Optional['DirectoryProfile'], Optional[str]]:
        """``(profile, profile_name)`` a holder of *profile_name* and *held*
        should keep.

        The registered profile named *profile_name* wins. Otherwise a held
        profile that was not removed is kept, with the name following it if
        one was set. Otherwise the result is ``(None, name)``: a holder with a
        name and no profile is scoped to a profile that does not exist, and
        must match no directory.
        """
        if profile_name:
            registered = DirectoryProfile.get_profile_by_name(profile_name)
            if registered is not None:
                return registered, profile_name
        if held is not None and not held.removed:
            return held, (held.name if profile_name else None)
        if not profile_name and held is not None:
            profile_name = held.name
        return None, profile_name

    @staticmethod
    def add_profile(profile: 'DirectoryProfile') -> bool:
        """
        Add a profile to the list.

        Args:
            profile: The DirectoryProfile to add

        Returns:
            True if added successfully, False if profile with same name already exists
        """
        existing = DirectoryProfile.get_profile_by_name(profile.name)
        if existing is not None:
            logger.error(_("Profile with name {0} already exists").format(profile.name))
            return False

        profile.removed = False
        DirectoryProfile.directory_profiles.append(profile)
        logger.info(_("Added profile {0}").format(profile.name))
        DirectoryProfile._notify(PROFILE_ADDED, profile)
        return True

    @staticmethod
    def remove_profile(profile: 'DirectoryProfile') -> bool:
        """Remove *profile* from the list. Returns False if it wasn't in it."""
        for i, p in enumerate(DirectoryProfile.directory_profiles):
            if p is profile:
                del DirectoryProfile.directory_profiles[i]
                profile.removed = True
                logger.info(_("Removed profile {0}").format(profile.name))
                DirectoryProfile._notify(PROFILE_REMOVED, profile)
                return True
        return False

    @staticmethod
    def update_profile(old_name: str, new_profile: 'DirectoryProfile') -> bool:
        """
        Update an existing profile in place: name, directories and file lists are copied
        from *new_profile* onto the registered profile named *old_name*.

        Returns:
            True if updated successfully, False if new name conflicts with existing profile
        """
        old_profile = DirectoryProfile.get_profile_by_name(old_name)
        if old_profile is None:
            logger.error(_("Profile {0} not found").format(old_name))
            return False

        if new_profile.name != old_name:
            existing = DirectoryProfile.get_profile_by_name(new_profile.name)
            if existing is not None and existing is not old_profile:
                logger.error(_("Profile with name {0} already exists").format(new_profile.name))
                return False

        old_profile.name = new_profile.name
        if new_profile is not old_profile:
            old_profile.directories = DirectoryProfile.dedupe_directories(list(new_profile.directories))
            old_profile.file_lists = DirectoryProfile.dedupe_file_lists(list(new_profile.file_lists))

        logger.info(_("Updated profile {0} -> {1}").format(old_name, new_profile.name))
        if new_profile.name != old_name:
            DirectoryProfile._notify(PROFILE_RENAMED, old_profile, old_name)
        return True

    @staticmethod
    def get_profile_by_name(name: str) -> Optional['DirectoryProfile']:
        """Get a profile by name. Returns None if not found."""
        for profile in DirectoryProfile.directory_profiles:
            if name == profile.name:
                return profile
        return None
