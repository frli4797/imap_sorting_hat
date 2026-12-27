"""One mailbox view of retained import history and indexed observations."""

from dataclasses import dataclass

from .account_mailbox import mailbox_binding
from .index_library import IndexedExample, examples_in_scope, scoped_id
from .message import Message
from .training_library import archive_library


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
    """Read both sources and support current training rules during the transition."""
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


def message_library(registry, owner, account):
    """Read retained messages and owned labels for the current mailbox."""
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        scope, settings = scoped_id(db, registry, owner, account)
        archive = archive_library(db, owner, account, mailbox_binding(settings.values))
        yield from examples_in_library(db, owner, account, scope, settings, archive[0] if archive else None)
