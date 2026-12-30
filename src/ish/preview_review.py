"""Extract display-only fields from the existing bounded preview reads."""

from datetime import datetime, timezone
from email import policy
from email.errors import MessageError
from email.header import decode_header
from email.parser import BytesHeaderParser, BytesParser

from bs4 import BeautifulSoup, ParserRejectedMarkup

from .imap import BODY_KEY, HEADER_KEY

HEADER_CHARACTERS = 240
EXCERPT_CHARACTERS = 320
PARSE_ERRORS = (MessageError, ValueError, TypeError, LookupError, IndexError, RecursionError)


def _decode(data: bytes, charset: str | None) -> str:
    """Replace invalid characters and fall back when a charset is unusable."""
    try:
        return data.decode(charset or "utf-8", errors="replace")
    except (LookupError, UnicodeError, TypeError):
        return data.decode("utf-8", errors="replace")


def _compact(text: str, limit: int) -> str | None:
    """Remove nonprinting characters and bound display text to one short string."""
    cleaned = " ".join(
        "".join(character for character in word if character.isprintable())
        for word in text.split()
    ).strip()
    if len(cleaned) > limit:
        return cleaned[:limit - 1].rstrip() + "…"
    return cleaned or None


def _header(headers, name: str) -> str | None:
    """Decode a display header without trusting its syntax as an address or date."""
    try:
        chunks = decode_header(headers.get(name, ""))
        text = "".join(_decode(chunk, charset) if isinstance(chunk, bytes) else chunk
                       for chunk, charset in chunks)
        return _compact(text, HEADER_CHARACTERS)
    except PARSE_ERRORS:
        return None


def _excerpt(raw_message: bytes) -> str | None:
    """Prefer inline plain text and extract only text from an HTML-only body."""
    try:
        message = BytesParser(policy=policy.default).parsebytes(raw_message)
        body = message.get_body(preferencelist=("plain", "html"))
        if body is not None:
            content = body.get_payload(decode=True) or b""
            text = _decode(content, body.get_content_charset())
            if body.get_content_subtype() == "html":
                text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
            return _compact(text, EXCERPT_CHARACTERS)
    except (*PARSE_ERRORS, ParserRejectedMarkup):
        pass
    return None


def _received_at(internal_date, *, preserve_offset=False) -> str | None:
    """Serialize a server-supplied received time when its offset is known."""
    try:
        if isinstance(internal_date, datetime) and internal_date.utcoffset() is not None:
            value = internal_date if preserve_offset else internal_date.astimezone(timezone.utc)
            return value.isoformat(timespec="seconds")
    except (OverflowError, ValueError):
        pass
    return None


def review_fields(parts: dict, internal_date) -> dict:
    """Build ephemeral review fields independently of the embedding text."""
    try:
        headers = BytesHeaderParser().parsebytes(parts.get(HEADER_KEY, b""))
    except PARSE_ERRORS:
        headers = {}
    return {
        "sender": _header(headers, "From"),
        "subject": _header(headers, "Subject"),
        "received_at": _received_at(internal_date),
        "excerpt": _excerpt(parts.get(BODY_KEY, b"")),
    }
