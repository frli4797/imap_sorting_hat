"""Read UID-bound source flags and private Message-ID evidence for MOVE claims."""

import hmac
import re

from imapclient.response_parser import parse_response

MESSAGE_ID_LIMIT = 1024
MESSAGE_ID_FETCH = f"BODY.PEEK[HEADER.FIELDS (MESSAGE-ID)]<0.{MESSAGE_ID_LIMIT}>"
_MESSAGE_ID_PREFIXES = (b"BODY[HEADER.FIELDS (MESSAGE-ID)]", b'BODY[HEADER.FIELDS ("MESSAGE-ID")]')
_MESSAGE_ID_SECTIONS = tuple(prefix + b"<0>" for prefix in _MESSAGE_ID_PREFIXES)
MESSAGE_ID_SECTION = _MESSAGE_ID_SECTIONS[0]

_FLAG = re.compile(rb'\\?[^\x00-\x20\x7f(){%*"\\\]]+')
_ATOM = rb"[a-zA-Z0-9!#$%&'*+/=?^_`{|}~-]+"
_DOT_ATOM = _ATOM + rb"(?:\." + _ATOM + rb")*"
_FOLDING_SPACE = rb"[ \t]*(?:\r\n[ \t]+)*"
_HEADER = re.compile(
    rb"(?i:message-id):" + _FOLDING_SPACE
    + rb"(<" + _DOT_ATOM + rb"@(?:" + _DOT_ATOM + rb"|\[[!-Z^-~]*\])>)"
    + _FOLDING_SPACE + rb"\r\n\r\n",
)


class SourceFetchRejected(Exception):
    """Report a tagged FETCH rejection on a session still in selected state."""


def fetch_move_source(imap, uid, *, include_message_id):
    """Fetch once and keep only fields from fragments with the requested UID."""
    if type(uid) is not int or not 1 <= uid < 2 ** 32:
        raise ValueError("Invalid source UID.")
    wire = imap._imap
    fields = f"(UID FLAGS {MESSAGE_ID_FETCH})" if include_message_id else "(UID FLAGS)"
    # Clear buffered unsolicited FETCH data. Read the tagged status directly
    # because imaplib's _command_complete turns BAD into a generic exception.
    wire.response("FETCH")
    tag = wire._command("UID", "FETCH", str(uid), fields)
    wire._check_bye()
    status, _ = wire._get_tagged_response(tag)
    wire._check_bye()
    _, raw = wire.response("FETCH")
    if wire.state != "SELECTED":
        raise ValueError("Source session is no longer selected.")
    if status in ("NO", "BAD"):
        raise SourceFetchRejected
    if status != "OK":
        raise ValueError("Unexpected source FETCH status.")

    flags, sections = [], []
    fragments = iter(parse_response(raw))
    for sequence, parts in zip(fragments, fragments, strict=True):
        if type(sequence) is not int or sequence < 1 or not isinstance(parts, tuple) or len(parts) % 2:
            raise ValueError("Malformed source FETCH fragment.")
        pairs = [(key.upper(), value) for key, value in zip(parts[::2], parts[1::2])]
        claimed = [value for key, value in pairs if key == b"UID"]
        if claimed != [uid]:
            continue
        flags.extend(value for key, value in pairs if key == b"FLAGS")
        if include_message_id:
            # Count both spellings at every offset before accepting a single complete section.
            sections.extend((key, value) for key, value in pairs if key.startswith(_MESSAGE_ID_PREFIXES))
    flags = flags[0] if len(flags) == 1 else None
    if not isinstance(flags, tuple) or any(not isinstance(flag, bytes) or not _FLAG.fullmatch(flag) for flag in flags):
        return None, None
    section = sections[0][1] if len(sections) == 1 and sections[0][0] in _MESSAGE_ID_SECTIONS else None
    return flags, section


def message_id_fingerprint(db, binding, section):
    """Fingerprint one complete filtered header using the recorded mailbox binding."""
    if not isinstance(section, bytes) or len(section) >= MESSAGE_ID_LIMIT:
        return None
    match = _HEADER.fullmatch(section)
    if match is None:
        return None
    secret, = db.execute("SELECT secret FROM imap_revision_key WHERE id=1").fetchone()
    return hmac.digest(secret, b"move-message-id-v1\0" + binding.encode("ascii") + b"\0" + match[1], "sha256")
