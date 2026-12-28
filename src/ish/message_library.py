"""One mailbox view of retained import history and indexed observations."""

import json
from dataclasses import dataclass

from .account_mailbox import mailbox_binding
from .index_library import (
    IndexedExample, decoded_content_key, encode_index_content, examples_in_scope, matches_index_content_key, scoped_id,
)
from .message import Message
from .training_library import HISTORY_ONLY_FORMAT, TrainingConflict, _library_exists, archive_library


@dataclass(frozen=True)
class LibraryExample:
    """A retained import label or a label owned by one scoped observation."""

    key: str
    message: Message
    label: str | None
    state: str
    observation: IndexedExample | None = None

    @property
    def retained(self):
        """Identify imported history without fabricating a current IMAP identity."""
        return self.observation is None


def examples_in_library(db, owner, account, scope, settings, archive, *, operating=False):
    """Keep the training projection until step 6 adopts observation-owned labels."""
    if archive:
        for key, sender, to, subject, body, folder, state in db.execute(
            """SELECT c.msg_hash, c.from_addr, c.to_addr, c.subject, c.body, l.folder, l.state
               FROM training_content c JOIN training_labels l USING (library_id, msg_hash)
               WHERE c.library_id=? ORDER BY c.msg_hash""", (archive,),
        ):
            yield LibraryExample(key, Message(None, sender, to, subject, body), folder, state)
    if scope is not None:
        for copy in examples_in_scope(db, scope, settings, owner, account, include_library_labels=not operating):
            label = copy.label if operating else copy.library_label
            yield LibraryExample(copy.message.hash(), copy.message, label, copy.state, copy)


def verified_history_message(key, reference, expected, payload):
    """Validate a retained source record against its scoped content reference."""
    try:
        fields = json.loads(payload)
        if (isinstance(fields, list) and len(fields) == 4
                and all(field is None or type(field) is str for field in fields)):
            message = Message(None, *fields)
            if (key == message.hash() and matches_index_content_key(reference, message)
                    and decoded_content_key(encode_index_content(message)) == expected):
                return message
    except (TypeError, ValueError, RecursionError):
        pass
    raise TrainingConflict("A retained history content reference failed verification.")


def _history_examples(db, owner, account, scope, binding):
    """Read history-only rows through the account's own index scope."""
    if not _library_exists(db) or not db.execute(
        """SELECT 1 FROM training_libraries
           WHERE owner_id=? AND account_id=? AND binding=? AND source_format=?""",
        (owner, account, binding, HISTORY_ONLY_FORMAT),
    ).fetchone():
        return
    if scope is None:
        raise TrainingConflict("The retained history mailbox scope is missing.")
    for key, reference, expected, payload, folder, state in db.execute(
        """SELECT c.msg_hash, c.index_content_key, c.expected_content_digest, i.payload, l.folder, l.state
           FROM training_libraries b JOIN training_content c ON c.library_id=b.id
           LEFT JOIN index_content i ON i.scope=? AND i.hash=c.index_content_key
           LEFT JOIN training_labels l ON l.library_id=c.library_id AND l.msg_hash=c.msg_hash
           WHERE b.owner_id=? AND b.account_id=? AND b.binding=? AND b.source_format=?
           ORDER BY c.msg_hash""", (scope, owner, account, binding, HISTORY_ONLY_FORMAT),
    ):
        if state is None:
            raise TrainingConflict("A retained history label is missing.")
        yield LibraryExample(key, verified_history_message(key, reference, expected, payload), folder, state)


def message_library(registry, owner, account):
    """Read retained messages and owned labels for the current mailbox."""
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        scope, settings = scoped_id(db, registry, owner, account)
        binding = mailbox_binding(settings.values)
        archive = archive_library(db, owner, account, binding)
        yield from _history_examples(db, owner, account, scope, binding)
        yield from examples_in_library(db, owner, account, scope, settings, archive[0] if archive else None)
