"""Private diagnostic fingerprints for registry MOVE claims."""

import hmac
import re

MESSAGE_ID_LIMIT = 1024
MESSAGE_ID_FETCH = f"BODY.PEEK[HEADER.FIELDS (MESSAGE-ID)]<0.{MESSAGE_ID_LIMIT}>"
MESSAGE_ID_SECTION = b"BODY[HEADER.FIELDS (MESSAGE-ID)]<0>"

_ATOM = rb"[a-zA-Z0-9!#$%&'*+/=?^_`{|}~-]+"
_DOT_ATOM = _ATOM + rb"(?:\." + _ATOM + rb")*"
_FOLDING_SPACE = rb"[ \t]*(?:\r\n[ \t]+)*"
_HEADER = re.compile(
    rb"(?i:message-id):" + _FOLDING_SPACE
    + rb"(<" + _DOT_ATOM + rb"@(?:" + _DOT_ATOM + rb"|\[[!-Z^-~]*\])>)"
    + _FOLDING_SPACE + rb"\r\n\r\n",
)


def message_id_fingerprint(db, binding, section):
    """Fingerprint one complete filtered header using the recorded mailbox binding."""
    if not isinstance(section, bytes) or len(section) >= MESSAGE_ID_LIMIT:
        return None
    match = _HEADER.fullmatch(section)
    if match is None:
        return None
    secret, = db.execute("SELECT secret FROM imap_revision_key WHERE id=1").fetchone()
    return hmac.digest(secret, b"move-message-id-v1\0" + binding.encode("ascii") + b"\0" + match[1], "sha256")
