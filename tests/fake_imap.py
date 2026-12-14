from copy import deepcopy
from dataclasses import dataclass, field
from email.message import EmailMessage
from pathlib import Path
from typing import Iterable

import imapclient
import yaml

from ish.imap import BODY_KEY, HEADER_KEY


@dataclass
class FakeMailboxMessage:
    """Message fixture stored by the in-memory IMAP client."""

    subject: str
    from_addr: str
    to_addr: str
    body: str
    flags: set = field(default_factory=set)

    def raw_parts(self) -> dict[bytes, bytes]:
        header = (
            f"Subject: {self.subject}\r\n"
            f"From: {self.from_addr}\r\n"
            f"To: {self.to_addr}\r\n"
        ).encode("utf-8")
        message = EmailMessage()
        message["Subject"] = self.subject
        message["From"] = self.from_addr
        message["To"] = self.to_addr
        message.set_content(self.body)
        return {HEADER_KEY: header, BODY_KEY: message.as_bytes()}


class FakeImapClient:
    """Small in-memory stand-in for the imapclient API used by ImapHandler."""

    def __init__(self, folders: dict[str, dict[int, FakeMailboxMessage]]):
        self.folders = deepcopy(folders)
        self.selected_folder = None
        self.expunge_calls = []

    @classmethod
    def from_yaml(cls, path: str | Path):
        """Load a fake mailbox from a YAML fixture file."""
        with open(path, encoding="utf-8") as fixture:
            data = yaml.safe_load(fixture) or {}

        folders = {}
        for folder, messages in (data.get("folders") or {}).items():
            folders[folder] = {}
            for item in messages or []:
                folders[folder][int(item["uid"])] = FakeMailboxMessage(
                    subject=item.get("subject", ""),
                    from_addr=item.get("from", ""),
                    to_addr=item.get("to", ""),
                    body=item.get("body", ""),
                    flags=_parse_flags(item.get("flags", [])),
                )
        return cls(folders)

    def capabilities(self):
        return [b"MOVE"]

    def list_folders(self):
        return [((), b"/", name.encode("utf-8")) for name in self.folders]

    def select_folder(self, folder: str, readonly: bool = False):
        self.selected_folder = folder
        self.folders.setdefault(folder, {})

    def search(self, criteria=None):
        if self.selected_folder is None:
            raise AssertionError("select_folder must be called before search")
        if criteria is None:
            criteria = ["ALL"]
        criteria = [item.decode() if isinstance(item, bytes) else item for item in criteria]
        messages = self.folders[self.selected_folder]
        if "UNSEEN" in criteria:
            return [
                uid
                for uid, message in messages.items()
                if imapclient.SEEN not in message.flags
            ]
        return list(messages)

    def fetch(self, uids: Iterable[int], data):
        if self.selected_folder is None:
            raise AssertionError("select_folder must be called before fetch")
        return {
            uid: self.folders[self.selected_folder][uid].raw_parts()
            for uid in uids
        }

    def add_flags(self, uids: Iterable[int], flags, silent: bool = False):
        for uid in uids:
            self.folders[self.selected_folder][uid].flags.update(flags)

    def remove_flags(self, uids: Iterable[int], flags):
        for uid in uids:
            self.folders[self.selected_folder][uid].flags.difference_update(flags)

    def move(self, uids: Iterable[int], dest_folder: str):
        self.folders.setdefault(dest_folder, {})
        for uid in list(uids):
            self.folders[dest_folder][uid] = self.folders[self.selected_folder].pop(uid)

    def copy(self, uids: Iterable[int], dest_folder: str):
        self.folders.setdefault(dest_folder, {})
        for uid in uids:
            self.folders[dest_folder][uid] = deepcopy(self.folders[self.selected_folder][uid])

    def uid_expunge(self, uids: Iterable[int]):
        self.expunge_calls.append(list(uids))
        for uid in uids:
            self.folders[self.selected_folder].pop(uid, None)


def _parse_flags(flags) -> set:
    known_flags = {
        "DELETED": imapclient.DELETED,
        "FLAGGED": imapclient.FLAGGED,
        "SEEN": imapclient.SEEN,
    }
    parsed = set()
    for flag in flags or []:
        normalized = str(flag).upper().lstrip("\\")
        parsed.add(known_flags.get(normalized, flag))
    return parsed
