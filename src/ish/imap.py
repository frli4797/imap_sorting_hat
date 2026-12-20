import email.message
import logging
import re
import string
import time
from contextlib import suppress
from email.header import decode_header
from imaplib import IMAP4

# Import batched from itertools if available (Python 3.12+), else define a fallback
try:
    from itertools import batched  # Python 3.12+
except ImportError:
    # simple fallback for older Pythons
    def batched(iterable, n):
        it = iter(iterable)
        while True:
            batch = []
            for _ in range(n):
                try:
                    batch.append(next(it))
                except StopIteration:
                    break
            if not batch:
                break
            yield batch

import backoff
import bs4
import imapclient
from imapclient.exceptions import IMAPClientError

from .folders import ImapFolder, folder_from_list_response
from .settings import Settings
from .message import Message  # added

_RE_SYMBOL_SEQ = re.compile(r"(?<=\s)\W+(?=\s)")
_RE_WHITESPACE = re.compile(r"\s+")
_RE_COMBINE_CR = re.compile(r"\n+")
_RE_NO_ARROWS = re.compile(r"^([>])+", re.MULTILINE)
_BATCH_SIZE = 40

HEADER_KEY = b"BODY[HEADER.FIELDS (SUBJECT FROM TO CC BCC)]"
BODY_KEY = b"BODY[]"

base_logger = logging.getLogger("ish").getChild("imap")


def html2text(html: str) -> str:
    """Convert html to plain-text using beautifulsoup"""
    soup = bs4.BeautifulSoup(html, "html.parser")
    text = soup.get_text(separator=" ")
    text = "".join(filter(lambda x: x in string.printable, text))
    text = re.sub(r"&[a-z]{3,4};", " ", text)
    return text


def get_header(raw_header, key):
    header_str = ""
    email_headers = email.message_from_bytes(raw_header)
    header = email_headers[key]
    if header is None:
        return header_str

    for _header, c_set in decode_header(header):
        if isinstance(_header, str):
            header_str = f"{header_str} {_header}"
        else:
            try:
                header_str = f"{header_str} {_header.decode(c_set or 'utf-8')}"
            except LookupError:
                # Retry with utf-8, if we didn't find the codec.
                header_str = f"{header_str} {_header.decode('utf-8')}"

    return header_str.strip()


def mesg_to_text(mesg: email.message.Message) -> str:
    """Convert an email message to plain-text"""
    text = ""
    for part in mesg.walk():
        charset = part.get_content_charset() or "utf-8"
        if part.get_content_type() == "text/plain":
            payload_bytes = part.get_payload(decode=True) or b""
            text += payload_bytes.decode(charset, errors="ignore")
        elif part.get_content_type() == "text/html":
            payload_bytes = part.get_payload(decode=True) or b""
            text += html2text(payload_bytes.decode(charset, errors="ignore"))

    text = _RE_SYMBOL_SEQ.sub("", text)
    text = _RE_WHITESPACE.sub(" ", text)
    text = _RE_COMBINE_CR.sub(" ", text)
    text = _RE_NO_ARROWS.sub("", text)
    return text


class ImapHandler:
    """Access an IMAP mailbox, optionally without allowing mailbox changes."""

    def __init__(self, settings: Settings, readonly=False) -> None:
        self.__settings = settings
        self.__imap_conn = None
        self.logger = logging.getLogger("ish").getChild(self.__class__.__name__)
        self.__readonly = readonly
        self.__capabilities = None

    @property
    def capabilities(self) -> list:
        return self.__capabilities

    @property
    def has_move(self) -> bool:
        if self.__capabilities is None:
            return False
        return "MOVE" in self.__capabilities

    def get_connection(self):
        return self.__imap_conn

    def connect_imap(self) -> bool:
        """Connect and report final capability failures without provider text."""
        if not self.__settings.imap_host or not self.__settings.username:
            return False
        self._discard_connection()
        try:
            return self._connect_imap_attempt()
        except Exception:
            self.logger.error("Could not read IMAP capabilities.")
            return False

    @backoff.on_exception(
        backoff.expo,
        (IOError, IMAP4.error, IMAPClientError),
        max_tries=5,
        logger=None,
        on_backoff=lambda details: base_logger.warning(
            "Backing off %.1f seconds after IMAP capability attempt %i",
            details["wait"],
            details["tries"],
        ),
    )
    def _connect_imap_attempt(self) -> bool:
        """Retry transient capability errors on a fresh authenticated connection."""
        connection = None
        try:
            try:
                connection = imapclient.IMAPClient(self.__settings.imap_host, ssl=True)
                connection.login(self.__settings.username, self.__settings.password)
            except Exception:
                self.logger.error("IMAP login failed.")
                return False
            self.__capabilities = [value.decode() for value in connection.capabilities()]
            self.__imap_conn = connection
            self.logger.debug("IMAP connection ready with %d capabilities.", len(self.__capabilities))
            return True
        finally:
            if connection is not None and self.__imap_conn is not connection:
                with suppress(Exception):
                    connection.shutdown()

    def __del__(self):
        self.close()

    def __reconnect(self):
        """Stop the operation when a replacement connection cannot be established."""
        self.logger.warning("Error communicating with IMAP server. Reconnecting.")
        if not self.connect_imap():
            raise IMAPClientError("IMAP reconnection failed.")

    def _discard_connection(self):
        """Clear and shut down an unusable session without sending another command."""
        connection, self.__imap_conn = self.__imap_conn, None
        self.__capabilities = None
        if connection is not None:
            with suppress(Exception):
                connection.shutdown()

    def _active_connection(self):
        """Require a session without silently reconnecting for a mail operation."""
        if self.__imap_conn is None:
            raise IMAPClientError("No active IMAP connection.")
        return self.__imap_conn

    def close(self):
        if self.__imap_conn is not None:
            self.logger.debug("Cleaning up imap connection")
            try:
                self.__imap_conn.logout()
            except IMAP4.error:
                self.logger.debug("Error logging out from imap.")
            except Exception:
                self.logger.debug("Unexpected error closing the IMAP connection.")
            finally:
                self.__imap_conn = None
                self.__capabilities = None

    @backoff.on_exception(
        backoff.expo,
        (IOError, IMAP4.error, IMAPClientError),
        max_tries=5,
        logger=None,
        on_backoff=lambda details: base_logger.warning(
            "Backing off %0.1f seconds on %i listing folders with IMAP",
            details["wait"],
            details["tries"],
        ),
    )
    def list_folders(self) -> list[str]:
        """Return mailbox names for callers that expect the legacy API."""
        return [folder.name for folder in self.list_folder_metadata()]

    def list_folder_metadata(self) -> list[ImapFolder]:
        """Refresh folder metadata, reestablishing a missing session on a new poll."""
        if self.__imap_conn is None:
            self.__reconnect()
        try:
            return self.__list_folder_metadata()
        except (OSError, IMAPClientError):
            self.logger.warning("Could not list IMAP folder metadata. Reconnecting.")
            self.__reconnect()
            try:
                return self.__list_folder_metadata()
            except (OSError, IMAPClientError):
                self._discard_connection()
                raise IMAPClientError("Could not list IMAP folder metadata.") from None

    def __list_folder_metadata(self) -> list[ImapFolder]:
        """Fetch and normalize raw LIST responses from the active connection."""
        return [
            folder_from_list_response(response)
            for response in self._active_connection().list_folders()
        ]

    def fetch(self, uids: list) -> dict:
        """Will fetch a set of email based on the list of uids. Any list extending
            a certain size will be batched.

        Args:
            uids (list): a list of uids for emails to be feteched

        Returns:
            dict: All fetched emails
        """
        if not uids:
            return {}
        self._active_connection()
        try:
            return self.__fetch(uids)
        except IMAPClientError:
            self.logger.warning("Could not fetch IMAP messages. Reconnecting.")
            self.__reconnect()
            return self.__fetch(uids)

    def __fetch(self, uids) -> dict:
        all_mails = {}
        batched_uids = list(batched(uids, _BATCH_SIZE))
        index = 0
        for uid_batch in batched_uids:
            index += 1
            self.logger.debug("\t Batch %i/%i", index, len(batched_uids))
            time.sleep(1)
            all_mails.update(self.__fetch_batch(uid_batch))

        return all_mails

    @backoff.on_exception(
        backoff.expo,
        (IOError, IMAP4.error, IMAPClientError),
        max_tries=4,
        logger=None,
        on_backoff=lambda details: base_logger.warning(
            "Backing off %0.1f seconds after %i tries",
            details["wait"],
            details["tries"],
        ),
    )
    def __fetch_batch(self, uid_batch: list):
        """Fetch message parts, using PEEK to protect read status in read-only mode."""
        fields = [HEADER_KEY, BODY_KEY]
        if self.__readonly:
            # The server still returns BODY[...] keys for BODY.PEEK[...] requests.
            fields = [field.replace(b"BODY[", b"BODY.PEEK[", 1) for field in fields]
        return self._active_connection().fetch(uid_batch, fields)

    @backoff.on_exception(
        backoff.expo,
        (IOError, IMAP4.error, IMAPClientError),
        max_tries=5,
        logger=None,
        on_backoff=lambda details: base_logger.warning(
            "Backing off %0.1f seconds on %i searching IMAP",
            details["wait"],
            details["tries"],
        ),
    )
    def search(self, folder: str, search_args=None) -> list[int]:
        """Searches for messages in imap folder

        Args:
            folder (str): the folder
            search_args (Any, optional): Search criteria. Defaults to ["ALL"].

        Returns:
            list: list of uids
        """
        connection = self._active_connection()
        try:
            return self.__search(connection, folder, search_args)
        except IMAPClientError:
            self.logger.warning("Could not search the IMAP folder. Reconnecting.")
            self.__reconnect()
            return self.__search(self._active_connection(), folder, search_args)

    def __search(self, connection, folder: str, search_args=None) -> list[int]:
        if search_args is None:
            search_args = ["ALL"]
        connection.select_folder(folder, self.__readonly)
        return connection.search(search_args)

    @backoff.on_exception(
        backoff.expo,
        (IOError, IMAP4.error, IMAPClientError),
        max_tries=2,
        logger=None,
    )
    def move(
        self,
        folder: str,
        uids,
        dest_folder: str,
        flag_messages=True,
        flag_unseen=True,
    ) -> int:
        """Move messages from one folder to another on a writable connection.

        Args:
            folder (str): source folder
            uids (list): message uids
            dest_folder (str): destination folder
            flag_messages (bool, optional): Whether to flag messages moved. Defaults to True.
            flag_unseen (bool, optional): Make moved messages unread.
        Returns:
            int: number of messages moved
        """
        if self.__readonly:
            raise PermissionError("Cannot move messages on a read-only IMAP connection")

        # Accept any iterable of uids except str/bytes; normalize to list
        from collections.abc import Iterable
        if isinstance(uids, (str, bytes)) or not isinstance(uids, Iterable):
            self.logger.error(
                "Expected the uids to be a non-string iterable moving from folder %s to folder %s",
                folder,
                dest_folder,
            )
            raise ValueError("Expected uids to be a non-string iterable")
        uids = list(uids)
        if not uids:
            return 0
        connection = self._active_connection()
        connection.select_folder(folder, self.__readonly)
        if flag_messages:
            connection.add_flags(uids, [imapclient.FLAGGED])
        if flag_unseen:
            # For some reason it seems like adding a flag also put a message as "SEEN"
            # thus we need to make it "UNSEEN" again
            connection.remove_flags(uids, [imapclient.SEEN])

        # Move in imap is a combination of operations. Copy, delete and expunge.
        # Unless the move capability exists.
        if self.has_move:
            connection.move(uids, dest_folder)
        else:
            connection.copy(uids, dest_folder)
            connection.add_flags(uids, [imapclient.DELETED], silent=True)
            connection.uid_expunge(uids)
        self.logger.info("Moved from %s to %s: %i", folder, dest_folder, len(uids))
        return len(uids)

    def parse_mesg(self, p_mesg: dict) -> Message:
        """Parse raw IMAP message parts into a message."""
        return parse_message(p_mesg)


def parse_message(parts: dict) -> Message:
    """Parse raw IMAP message parts without opening a mailbox."""
    # Some IMAP dialects respond with the keys containing double quotes and some not.
    # Let's strip the quotes
    mesg = {k.replace(b'"', b""): v for k, v in parts.items()}

    raw_header = mesg.get(HEADER_KEY)
    raw_body = mesg.get(BODY_KEY)

    payload = email.message_from_bytes(raw_body or b"")
    body_text = mesg_to_text(payload) if raw_body is not None else ""

    to_addr = get_header(raw_header, "TO") if raw_header is not None else ""
    to_addr += get_header(raw_header, "CC") if raw_header is not None else ""
    from_addr = get_header(raw_header, "FROM") if raw_header is not None else ""
    subject = get_header(raw_header, "SUBJECT").removeprefix("**SPAM**").strip() if raw_header is not None else ""

    mesg_dict = Message(
        uid=None,
        from_addr=from_addr,
        to_addr=to_addr,
        subject=subject,
        body=f"Subject: {subject}. {body_text}",
    )

    return mesg_dict
