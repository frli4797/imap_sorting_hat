import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class ImapFolder:
    """Normalized IMAP mailbox metadata used to reason about folder hierarchy."""

    name: str
    delimiter: str | None
    flags: tuple[str, ...]

    @property
    def selectable(self) -> bool:
        """Return whether IMAP allows this folder to be selected and searched."""
        return "noselect" not in self.flags and "nonexistent" not in self.flags

    def parent_name(self) -> str | None:
        """Return the immediate parent folder name, if the folder is nested."""
        if not self.delimiter or self.delimiter not in self.name:
            return None
        return self.name.rsplit(self.delimiter, 1)[0]

    def is_descendant_of(self, folder_name: str) -> bool:
        """Return whether this folder is nested below the given folder name."""
        if not self.delimiter:
            return False
        if mailbox_name_key(folder_name) == "INBOX":
            root, separator, _ = self.name.partition(self.delimiter)
            return bool(separator) and mailbox_name_key(root) == "INBOX"
        return self.name.startswith(f"{folder_name}{self.delimiter}")


@dataclass(frozen=True)
class ResolvedFolders:
    """Concrete folder lists derived from settings and discovered IMAP metadata."""

    scan_folders: list[str]
    training_folders: list[str]
    move_targets: list[str]
    ignored_folders: set[str]


@dataclass(frozen=True)
class ConfiguredFolder:
    """Folder selection from settings, including optional descendant expansion."""

    name: str
    include_subfolders: bool = False


def mailbox_name_key(name: str) -> str:
    """Compare the special INBOX name case-insensitively and preserve other names."""
    return "INBOX" if name.isascii() and name.upper() == "INBOX" else name


def folder_from_list_response(response: tuple) -> ImapFolder:
    """Convert an IMAP LIST response tuple into normalized folder metadata."""
    flags, delimiter, name = response
    return ImapFolder(
        name=_to_text(name),
        delimiter=_to_text(delimiter) if delimiter not in (None, b"") else None,
        flags=tuple(_normalize_flag(flag) for flag in flags),
    )


def resolve_folders(
    source_folders: Sequence[Any],
    destination_folders: Sequence[Any],
    ignore_folders: Sequence[Any],
    available_folders: Iterable[ImapFolder],
    logger: logging.Logger | None = None,
) -> ResolvedFolders:
    """Resolve configured folder roots into scan folders and leaf move targets."""
    folders = list(available_folders)
    ignored = set(_expand_configured_folders(ignore_folders, folders))
    training_folders = [
        folder
        for folder in _expand_configured_folders(
            destination_folders,
            folders,
            leaf_only=True,
            logger=logger,
        )
        if folder not in ignored
    ]
    excluded_from_scan = ignored.union(training_folders)
    scan_folders = [
        folder
        for folder in _expand_configured_folders(source_folders, folders)
        if folder not in excluded_from_scan
    ]
    return ResolvedFolders(
        scan_folders=_dedupe(scan_folders),
        training_folders=_dedupe(training_folders),
        move_targets=_dedupe(training_folders),
        ignored_folders=ignored,
    )


def _expand_configured_folders(
    configured_folders: Sequence[Any],
    available_folders: Sequence[ImapFolder],
    *,
    leaf_only: bool = False,
    logger: logging.Logger | None = None,
) -> list[str]:
    """Expand configured folder names against available folders and constraints."""
    by_name = {mailbox_name_key(folder.name): folder for folder in available_folders}
    expanded: list[str] = []

    for configured_entry in configured_folders:
        configured = configured_folder_from_entry(configured_entry)
        matches = _matching_folders(
            configured.name,
            available_folders,
            configured.include_subfolders,
        )
        for folder in matches:
            if not folder.selectable:
                continue
            if leaf_only and _has_selectable_child(folder, available_folders):
                _log_parent_move_target_skip(folder, configured, logger)
                continue
            expanded.append(folder.name)

        configured_folder = by_name.get(mailbox_name_key(configured.name))
        if (
            leaf_only
            and configured_folder is not None
            and configured_folder.selectable
            and _has_selectable_child(configured_folder, available_folders)
            and logger is not None
        ):
            logger.warning(
                "Messages directly in destination parent folder %s are not used for training.",
                configured_folder.name,
            )

    return _dedupe(expanded)


def configured_folder_from_entry(entry: Any) -> ConfiguredFolder:
    """Normalize string and mapping settings entries into folder selections."""
    if isinstance(entry, str):
        return ConfiguredFolder(name=entry)
    if isinstance(entry, Mapping):
        name = entry.get("name")
        if name in (None, ""):
            raise ValueError("Folder configuration entries must include a name")
        return ConfiguredFolder(
            name=str(name),
            include_subfolders=_to_bool(entry.get("include_subfolders", False)),
        )
    raise TypeError("Folder configuration entries must be strings or mappings")


def _log_parent_move_target_skip(
    folder: ImapFolder,
    configured: ConfiguredFolder,
    logger: logging.Logger | None,
) -> None:
    """Log why a selectable parent folder is not used as a move target."""
    if mailbox_name_key(folder.name) != mailbox_name_key(configured.name) or logger is None:
        return
    if configured.include_subfolders:
        logger.warning(
            "Folder %s has selectable subfolders; using leaf subfolders as move targets.",
            folder.name,
        )
        return
    logger.warning(
        "Folder %s has selectable subfolders and is not a leaf move target; "
        "set include_subfolders: true to use its leaf subfolders.",
        folder.name,
    )


def _matching_folders(
    configured: str,
    available_folders: Sequence[ImapFolder],
    include_descendants: bool,
) -> list[ImapFolder]:
    """Return exact folder matches plus descendants when requested."""
    matches: list[ImapFolder] = []
    configured_key = mailbox_name_key(configured)
    for folder in available_folders:
        if mailbox_name_key(folder.name) == configured_key or (
            include_descendants and folder.is_descendant_of(configured)
        ):
            matches.append(folder)
    return matches


def _has_selectable_child(
    folder: ImapFolder,
    available_folders: Sequence[ImapFolder],
) -> bool:
    """Return whether the folder has any selectable descendant folders."""
    return any(
        other.selectable and other.is_descendant_of(folder.name)
        for other in available_folders
    )


def _dedupe(items: Iterable[str]) -> list[str]:
    """Return items without duplicates while preserving first-seen order."""
    return list(dict.fromkeys(items))


def _normalize_flag(flag) -> str:
    """Normalize IMAP flags for stable comparisons across server responses."""
    return _to_text(flag).lstrip("\\").lower()


def _to_bool(value: Any) -> bool:
    """Convert YAML-style boolean values into a strict Python boolean."""
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _to_text(value) -> str:
    """Convert bytes returned by IMAP libraries into text values."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)
