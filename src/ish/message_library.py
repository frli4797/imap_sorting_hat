"""One mailbox view of retained import history and indexed observations."""

from dataclasses import dataclass

from .account_mailbox import mailbox_binding
from .index_library import (
    IndexedExample, decode_stored_message, decoded_content_key, encode_index_content,
    examples_in_scope, matches_index_content_key, scoped_id,
)
from .message import Message
from .training_library import HISTORY_ONLY_FORMAT, LEGACY_HISTORY_FORMATS, TrainingConflict, retained_library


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


def verified_history_message(key, reference, expected, payload):
    """Validate a retained source record against its scoped reference and independent digest."""
    message = decode_stored_message(reference, payload)
    if (message is not None and key == message.hash()
            and decoded_content_key(encode_index_content(message)) == expected):
        return message
    raise TrainingConflict("A retained history content reference failed verification.")


def retained_examples(db, scope, library, *, after="", limit=-1, on_invalid=None):
    """Read one verified history range, reporting unusable payloads before grouping."""
    if library is None:
        return
    library_id, _, source_format = library
    converted = source_format == HISTORY_ONLY_FORMAT
    if converted:
        if scope is None:
            raise TrainingConflict("The retained history mailbox scope is missing.")
        payload = "c.index_content_key, c.expected_content_digest, i.payload"
        join = "LEFT JOIN index_content i ON i.scope=? AND i.hash=c.index_content_key"
        scope_args = (scope,)
    elif source_format in LEGACY_HISTORY_FORMATS:
        payload = "c.from_addr, c.to_addr, c.subject, c.body"
        join = ""
        scope_args = ()
    else:
        raise TrainingConflict("The retained history format is unsupported.")
    for key, folder, state, *fields in db.execute(
        f"""SELECT c.msg_hash, l.folder, l.state, {payload}
            FROM training_content c
            LEFT JOIN training_labels l USING (library_id, msg_hash)
            {join}
            WHERE c.library_id=? AND c.msg_hash>? ORDER BY c.msg_hash LIMIT ?""",
        (*scope_args, library_id, after, limit),
    ):
        try:
            if state is None:
                raise TrainingConflict("A retained history label is missing.")
            if converted:
                message = verified_history_message(key, *fields)
            else:
                message = Message(None, *fields)
                if (any(field is not None and type(field) is not str for field in fields)
                        or not matches_index_content_key(key, message)):
                    raise TrainingConflict("A retained history content key failed verification.")
        except TrainingConflict:
            if on_invalid is None:
                raise
            on_invalid(key)
            continue
        yield LibraryExample(key, message, folder, state)


def examples_in_library(db, owner, account, scope, settings, *, operating=False, on_invalid=None):
    """Read history and indexed labels without changing the existing training projection."""
    library = retained_library(db, owner, account, mailbox_binding(settings.values))
    invalid_history = None if on_invalid is None else lambda _: on_invalid(True)
    yield from retained_examples(db, scope, library, on_invalid=invalid_history)
    if scope is not None:
        invalid_copy = None if on_invalid is None else lambda: on_invalid(False)
        for copy in examples_in_scope(db, scope, settings, owner, account, include_library_labels=not operating,
                                      on_invalid=invalid_copy):
            label = copy.label if operating else copy.library_label
            yield LibraryExample(copy.message.hash(), copy.message, label, copy.state, copy)


def message_library(registry, owner, account):
    """Read retained messages and owned labels for the current mailbox."""
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        scope, settings = scoped_id(db, registry, owner, account)
        yield from examples_in_library(db, owner, account, scope, settings)
