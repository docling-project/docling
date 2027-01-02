# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import codecs
import logging
import re
from dataclasses import dataclass, replace
from datetime import datetime
from email.header import decode_header, make_header
from email.message import EmailMessage, Message
from email.utils import (
    collapse_rfc2231_value,
    format_datetime,
    formataddr,
    getaddresses,
    unquote,
)
from io import BytesIO
from pathlib import Path

from docling_core.types.doc import (
    ContentLayer,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
)

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.backend.calendar.parser import Component, parse_components, unfold_text
from docling.backend.calendar.render import add_calendar_components
from docling.backend.calendar_backend import holds_calendar, read_calendar_text
from docling.backend.html_backend import HTMLDocumentBackend
from docling.datamodel.backend_options import EmailBackendOptions, HTMLBackendOptions
from docling.datamodel.base_models import FormatToExtensions, InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError
from docling.utils.text_decoding import guess_encoding

# mail-parser is only installed by the `format-email` extra, but
# DocumentConverter imports every backend eagerly. Importing it at module load
# would therefore break `import docling` on installs that omit the extra (the
# slim packages in particular). Guard the import like the opendocument and xbrl
# backends do, and surface the failure only when an email is actually parsed.
# See https://github.com/docling-project/docling/issues/3613.
_MAILPARSER_AVAILABLE: bool = False
_MAILPARSER_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    import mailparser

    _MAILPARSER_AVAILABLE = True
except ImportError as e:  # pragma: no cover - import-time guard
    _MAILPARSER_IMPORT_ERROR = e

# python-oxmsg (MIT, from the python-docx/python-pptx author, built on olefile)
# reads Outlook .msg files. We assemble a standard email.message.EmailMessage
# from the parsed message, which mailparser then parses through the same path as
# .eml input. It ships in the `format-email` extra, so guard the import for the
# same slim-install reason as mailparser above.
_OXMSG_AVAILABLE: bool = False
_OXMSG_IMPORT_ERROR: ImportError | None = None
try:  # pragma: no cover - import-time guard
    from oxmsg import Message as OxMsgMessage

    _OXMSG_AVAILABLE = True
except ImportError as e:  # pragma: no cover - import-time guard
    _OXMSG_IMPORT_ERROR = e

# beautifulsoup4 reads the charset that the <meta> tag of an HTML body declares.
# It ships in the `format-email` extra through `format-html`, so guard the import
# for the same slim-install reason as mailparser above.
_BS4_AVAILABLE: bool = False
try:  # pragma: no cover - import-time guard
    from bs4.dammit import EncodingDetector

    _BS4_AVAILABLE = True
except ImportError:  # pragma: no cover - import-time guard
    pass

_log = logging.getLogger(__name__)

# RFC 5322 3.2.3 specials, minus "." which parses back unquoted and is common
# in real names. A rendered display name holding any of these is quoted.
_ADDRESS_SPECIALS = re.compile(r'[][()<>@,:;"\\]')
_ADDRESS_ESCAPES = re.compile(r'[\\"]')

# OLE2 / Compound File Binary signature that prefixes every Outlook .msg file.
_MSG_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"

# MAPI PidTagRecipientType (0x0C15) values on each .msg recipient row.
_RECIPIENT_TYPE_PROP_ID = 0x0C15
_RECIPIENT_TYPE_CC = 2
_RECIPIENT_TYPE_BCC = 3

# MAPI PidTagSender* properties on the .msg root properties, used to tell an
# internal Exchange sender (address type "EX", no SMTP address) from a
# regular one. python-oxmsg exposes them through Message.properties.
_SENDER_NAME_PROP_ID = 0x0C1A
_SENDER_SMTP_ADDRESS_PROP_ID = 0x5D01

_INSTALL_HINT = (
    "The 'mail-parser' package is required to process email files. "
    "Install it with `pip install 'docling-slim[format-email]'`."
)

_MSG_INSTALL_HINT = (
    "The 'python-oxmsg' package is required to process Outlook .msg files. "
    "Install it with `pip install 'docling-slim[format-email]'`."
)

# Gmail sends the invite.ics copy of an invitation as application/ics.
_CALENDAR_CONTENT_TYPES = frozenset({"text/calendar", "application/ics"})
_CALENDAR_ENTRIES = frozenset({"VEVENT", "VTODO", "VJOURNAL", "VFREEBUSY"})
# The calendar properties that are shown when a calendar has no entry.
_CALENDAR_LABELS = ("X-WR-CALNAME", "NAME", "X-WR-CALDESC", "DESCRIPTION")
# The delimiter mailparser puts between the parts of its whole-message body.
_MAILPARSER_BODY_DELIMITER = "\n--- mail_boundary ---\n"
# A charset that a ``<meta>`` tag can declare writes this text as ASCII bytes.
_ASCII_PROBE = "<meta>"
# Python codecs that write ASCII text as ASCII bytes but do not name a charset.
_NOT_CHARSETS = frozenset({"charmap", "idna", "raw-unicode-escape", "unicode-escape"})


@dataclass(frozen=True)
class _BodyParagraph:
    text: str
    content_layer: ContentLayer


def _get_param(part: Message, name: str) -> str:
    """Return a lowercase content-type parameter, also when RFC 2231 encoded.

    Args:
        part: The message part.
        name: The parameter name.

    Returns:
        The lowercase parameter value, or an empty string if it is not set.
    """
    return collapse_rfc2231_value(part.get_param(name, "")).lower()


def _is_plain_text_body(part: Message, inside_attachment: bool) -> bool:
    """Tell whether mailparser reads a text part as body text.

    mailparser adds such a ``text/plain`` part to ``text_plain`` and such a
    ``text/html`` part to ``text_html``.

    Args:
        part: The ``text/plain`` or ``text/html`` part.
        inside_attachment: Whether an enclosing part is an attachment.

    Returns:
        True if the part is a body part, False if it is an attachment.
    """
    disposition = part.get_content_disposition()
    if part.get_filename():
        return disposition == "inline" and not inside_attachment
    return disposition != "attachment"


def _get_plain_text_flows(message: Message) -> list[bool | None]:
    """Describe the flow of each plain-text body part, in the order of ``text_plain``.

    A part is a body part when it has content and mailparser adds it to
    ``text_plain``: it is not an attachment and it is not a named part inside an
    attachment container.

    Args:
        message: The parsed message.

    Returns:
        One value per part: ``None`` for fixed text, otherwise whether the part
        has ``delsp=yes``.
    """
    flows: list[bool | None] = []
    for part in _get_text_body_parts(message, "text/plain"):
        if _get_param(part, "format") == "flowed":
            flows.append(_get_param(part, "delsp") == "yes")
        else:
            flows.append(None)
    return flows


def _get_text_body_parts(message: Message, *content_types: str) -> list[Message]:
    """Return the body parts of the given types that mailparser reads as text.

    A part is a body part when it has content and it is not an attachment or a
    named part inside an attachment container.

    Args:
        message: The parsed message.
        content_types: The content types to return, such as ``text/plain``.

    Returns:
        The parts in message order.
    """
    parts: list[Message] = []
    attachment_descendants: set[Message] = set()
    for part in message.walk():
        inside_attachment = part in attachment_descendants
        # is_multipart() does not decode: get_payload() on a text part decodes
        # it with its charset label, which raises for a label with a NUL byte.
        if part.is_multipart():
            children = part.get_payload()
            disposition = part.get_content_disposition()
            if (
                inside_attachment
                or disposition not in (None, "inline")
                or (disposition != "inline" and part.get_filename())
            ):
                attachment_descendants.update(
                    child for child in children if isinstance(child, Message)
                )
            continue
        if (
            part.get_content_type() in content_types
            and _is_plain_text_body(part, inside_attachment)
            and part.get_payload(decode=True)
        ):
            parts.append(part)
    return parts


def _charset_codec(name: str) -> str | None:
    """Return the codec name of ``name`` if it names a charset for HTML.

    The name can come from the message, so any Python codec name is possible.
    Only a charset that writes ASCII text as ASCII bytes can be declared in a
    ``<meta>`` tag, which leaves out UTF-16 and UTF-32. Python codecs that pass
    that test but do not name a charset, such as ``unicode_escape``, are left
    out too.

    Args:
        name: The charset name.

    Returns:
        The codec name, or None if the name does not name such a charset.
    """
    try:
        codec = codecs.lookup(name).name
        if codec in _NOT_CHARSETS:
            return None
        if _ASCII_PROBE.encode(codec) != _ASCII_PROBE.encode("ascii"):
            return None
    except (LookupError, ValueError):
        # ValueError includes UnicodeError, and a name holding a NUL byte.
        return None
    return codec


def _declared_html_charset(payload: bytes) -> str | None:
    """Return the charset that the ``<meta>`` tag of an HTML part declares.

    Args:
        payload: The bytes of the HTML part.

    Returns:
        The codec name, or None if there is no usable declaration.
    """
    if not _BS4_AVAILABLE:
        return None
    declared = EncodingDetector.find_declared_encoding(payload, is_html=True)
    return _charset_codec(declared) if declared else None


def _label_undeclared_charset_parts(message: Message) -> bool:
    """Label text body parts that declare no charset but are not UTF-8.

    mailparser reads a part without a charset, or labelled US-ASCII, as UTF-8
    and replaces every byte it cannot decode. An HTML part gets the charset of
    its ``<meta>`` tag; any other part gets the guess of `decode_text` for text
    files. A part for which neither applies keeps its label.

    Args:
        message: The parsed message.

    Returns:
        True if a label changed, so that the message must be parsed again.
    """
    changed = False
    for part in _get_text_body_parts(message, "text/plain", "text/html"):
        label = _get_param(part, "charset")
        if label:
            try:
                if codecs.lookup(label).name != "ascii":
                    continue
            except (LookupError, ValueError):
                continue  # an unknown label is not replaced
        payload = part.get_payload(decode=True)
        if not isinstance(payload, bytes):
            continue
        try:
            payload.decode("utf-8")
        except UnicodeDecodeError:
            pass
        else:
            continue  # mailparser reads UTF-8 correctly
        charset = (
            _declared_html_charset(payload)
            if part.get_content_type() == "text/html"
            else None
        )
        if charset is not None:
            try:
                payload.decode(charset)
            except ValueError:  # UnicodeDecodeError, or UnicodeError from a codec
                # The sender named the charset, so another one is not guessed.
                continue
        else:
            charset = guess_encoding(payload)
            if charset is None:
                continue
            _log.warning(
                "Email text part declares no charset and is not UTF-8; "
                "decoded it as %s.",
                charset,
            )
        # set_param adds a second parameter beside an empty one.
        part.del_param("charset")
        part.set_param("charset", charset)
        changed = True
    return changed


def _unflow(text: str, delsp: bool) -> str:
    """Join the soft line breaks of a ``format=flowed`` text (RFC 3676, 4.2).

    A line ending in a space continues on the next line with the same quote
    depth. An empty line and the signature separator ``-- `` end a paragraph.
    The quote marks of a quoted line are normalized to ``>`` followed by one
    space.

    Args:
        text: The decoded text of the part.
        delsp: Whether the part has ``delsp=yes``, so that the space before a
            soft line break is not part of the text.

    Returns:
        The text with the soft line breaks joined.
    """
    lines: list[str] = []
    pending: list[str] = []
    pending_depth = 0
    for line in re.sub(r"\r\n|\r", "\n", text).split("\n"):
        stripped = line.lstrip(">")
        depth = len(line) - len(stripped)
        if stripped.startswith(" "):
            stripped = stripped[1:]
        joins = (
            bool(pending)
            and depth == pending_depth
            and stripped != ""
            and stripped != "-- "
        )
        if pending and not joins:
            lines.append("".join(pending))
            pending = []
        piece = stripped if joins else ">" * depth + (" " if depth else "") + stripped
        flowing = stripped.endswith(" ") and stripped != "-- "
        if flowing:
            pending.append(piece[:-1] if delsp else piece)
            pending_depth = depth
        else:
            lines.append("".join([*pending, piece]))
            pending = []
    if pending:
        lines.append("".join(pending))
    return "\n".join(lines)


def _is_calendar_part(part: Message) -> bool:
    if part.get_content_type() in _CALENDAR_CONTENT_TYPES:
        return True
    filename = part.get_filename()
    return (
        filename is not None
        and Path(filename).suffix.lower().removeprefix(".")
        in FormatToExtensions[InputFormat.CALENDAR]
    )


def _is_new_entry(entry: Component, seen: set[tuple[str, str, str]]) -> bool:
    uid = entry.text("UID").strip()
    if not uid:
        return True
    key = (uid, entry.text("RECURRENCE-ID").strip(), entry.text("SEQUENCE").strip())
    if key in seen:
        return False
    seen.add(key)
    return True


def _new_components(
    components: list[Component], seen: set[tuple[str, str, str]]
) -> list[Component]:
    """Return the components of one calendar part that add something to show.

    A calendar is kept when it has an entry that was not seen before. A
    calendar without entries is kept when it has a name or a description, as
    the .ics backend shows them.
    """
    kept: list[Component] = []
    for component in components:
        if component.name == "VCALENDAR":
            entries = [c for c in component.components if c.name in _CALENDAR_ENTRIES]
            if not entries:
                if any(component.text(name).strip() for name in _CALENDAR_LABELS):
                    kept.append(component)
                continue
            children = [
                child
                for child in component.components
                if child.name not in _CALENDAR_ENTRIES or _is_new_entry(child, seen)
            ]
            if any(child.name in _CALENDAR_ENTRIES for child in children):
                kept.append(replace(component, components=children))
        elif component.name in _CALENDAR_ENTRIES and _is_new_entry(component, seen):
            kept.append(component)
    return kept


def _merge_calendar_parts(
    calendar_parts: list[list[Component]],
) -> tuple[list[list[Component]], list[Component]]:
    """Join the calendar parts and keep the first copy of each entry.

    Gmail sends an invitation twice, as an inline part and as an invite.ics
    attachment. Two entries are the same when their UID, RECURRENCE-ID and
    SEQUENCE are the same.

    Returns:
        The parts that add something to show, and the components to show.
    """
    seen: set[tuple[str, str, str]] = set()
    shown_parts: list[list[Component]] = []
    merged: list[Component] = []
    for components in calendar_parts:
        kept = _new_components(components, seen)
        if kept:
            shown_parts.append(components)
            merged.extend(kept)
    return shown_parts, merged


def _without_repeated_descriptions(
    components: list[Component], body_text: str
) -> list[Component]:
    """Drop each entry description that the email body already holds.

    Outlook copies the whole plain-text body of an invitation into the
    DESCRIPTION of the event. The comparison ignores whitespace.

    Args:
        components: The calendar components to show.
        body_text: The body text with each run of whitespace as one space.

    Returns:
        The components without the repeated descriptions.
    """
    result: list[Component] = []
    for component in components:
        if component.name == "VCALENDAR":
            component = replace(
                component,
                components=_without_repeated_descriptions(
                    component.components, body_text
                ),
            )
        elif component.name in _CALENDAR_ENTRIES:
            component = replace(
                component,
                properties=[
                    prop
                    for prop in component.properties
                    if prop.name != "DESCRIPTION"
                    or " ".join(prop.value.split()) not in body_text
                ],
            )
        result.append(component)
    return result


class EmailDocumentBackend(DeclarativeDocumentBackend):
    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: EmailBackendOptions | None = None,
    ):
        # Raised before super().__init__() so a missing optional dependency
        # gives an actionable message rather than a NameError when mailparser
        # is dereferenced below.
        if not _MAILPARSER_AVAILABLE:
            raise ImportError(_INSTALL_HINT) from _MAILPARSER_IMPORT_ERROR
        if options is None:
            options = EmailBackendOptions()
        super().__init__(in_doc, path_or_stream, options)

        self.options: EmailBackendOptions = options
        self.valid = False
        self.is_msg = False
        self.mail: mailparser.MailParser | None = None
        # Sender display name for a .msg whose sender has no SMTP address
        # (see _msg_sender_header); "" for .eml input and SMTP senders.
        self._msg_sender_fallback = ""

        try:
            raw = self._read_bytes()
            self.is_msg = raw.startswith(_MSG_MAGIC)
            if self.is_msg:
                raw, self._msg_sender_fallback = self._msg_to_rfc822_bytes(raw)
            self.mail = mailparser.parse_from_bytes(raw)
            if _label_undeclared_charset_parts(self.mail.message):
                self.mail.parse()

            self.valid = self.mail is not None
        except ImportError:
            raise
        except Exception as exc:
            raise DocumentLoadError(
                f"Could not initialize email backend for file with hash {self.document_hash}."
            ) from exc

    def _read_bytes(self) -> bytes:
        if isinstance(self.path_or_stream, BytesIO):
            return self.path_or_stream.getvalue()
        if isinstance(self.path_or_stream, Path):
            return self.path_or_stream.read_bytes()
        raise TypeError(f"Unsupported input type: {type(self.path_or_stream)}")

    @staticmethod
    def _decode_rfc2047(value: str) -> str:
        """Decode any RFC 2047 encoded-words in a header string.

        Args:
            value: Raw header string, possibly containing RFC 2047 encoded-words.

        Returns:
            Decoded string, or *value* unchanged if decoding raises.
        """
        try:
            return str(make_header(decode_header(value)))
        except Exception:
            return value

    @staticmethod
    def _header_safe(value: str) -> str:
        """Collapse a header value to a single line of single-spaced text.

        `.msg` header assembly needs single-line values, and a decoded RFC 2047
        encoded-word must not stand up a forged header in the rendered document.
        `str.split()` covers every character `str.splitlines()` breaks on, and
        collapsing runs also unfolds a folded header to one space.
        Null bytes are stripped so non-Unicode .msg headers parse cleanly.

        Args:
            value: Header string to sanitize.

        Returns:
            Single-line, single-spaced string.
        """
        return " ".join(value.replace("\x00", "").split())

    @staticmethod
    def _msg_sender_header(
        sender: str, sender_name: str | None, smtp_address: str | None
    ) -> tuple[str | None, str]:
        """Split an oxmsg sender into a From header value and a name fallback.

        Returns the value to write into the projected ``From`` header (``None``
        to omit it) and the display name to show when the header does not
        survive parsing ("" when the sender has an SMTP address).

        A sender inside an Exchange organisation has no SMTP address:
        python-oxmsg returns the display name with the legacy Exchange DN in
        the angle brackets, e.g. ``Display Name </O=ORG/OU=.../CN=...>``.
        That is not a valid addr-spec, so mailparser drops the whole mailbox
        and the converted document loses its ``From:`` line. A bare display
        name fares no better: mailparser only keeps mailboxes with an
        address. For such a sender the header carries the display name alone
        (quoted when it holds specials) and the fallback lets ``convert()``
        render the name from the oxmsg properties instead of dropping it.
        """
        if "<" not in sender and "@" not in sender:
            # oxmsg falls back to the sent-representing name when no address
            # is recorded: a bare display name, which can hold a comma
            # ("Doe, Jonathan") that getaddresses() would split on.
            name = unquote(sender)
        else:
            parsed = getaddresses([sender])
            if len(parsed) != 1:
                # Ambiguous input (e.g. several addresses in the From header):
                # keep the sender exactly as oxmsg gave it.
                return sender, ""
            name, address = parsed[0]
            if "@" in address:
                # A real SMTP address: keep the sender exactly as oxmsg gave it.
                return sender, ""
            # oxmsg built this string from PidTagSenderName. getaddresses()
            # reads the "(FYDIBOHF23SPDLT)" group of a real legacy DN as a
            # comment and appends it to the name, so prefer the property.
            name = sender_name or name
        if not name:
            name = sender_name or ""
        name = EmailDocumentBackend._header_safe(name)

        if smtp_address and "@" in smtp_address:
            # An SMTP address is recorded even though oxmsg's sender string
            # shows the legacy DN (it prefers PidTagSenderEmailAddress over
            # PidTagSenderSmtpAddress). Use it; it parses back as a mailbox.
            smtp_address = EmailDocumentBackend._header_safe(smtp_address)
            if name:
                return (
                    f"{EmailDocumentBackend._quote_display_name(name)}"
                    f" <{smtp_address}>",
                    "",
                )
            return smtp_address, ""
        if not name:
            return None, ""

        # A bare name does not parse back as a mailbox, so it is returned as
        # the fallback as well: convert() shows it when mailparser yields no
        # sender for the projected message.
        quoted = EmailDocumentBackend._quote_display_name(name)
        return quoted, quoted

    @staticmethod
    def _recover_msg_body(data: bytes, message: OxMsgMessage) -> str | None:
        """Read the plain-text body from the OLE stream with the message codepage.

        When ``message.body`` fails (wrong codec or unknown codec), this reads
        the raw ``PtypString8`` bytes from the OLE compound file and decodes
        them with the message code page.  Returns ``None`` if the stream does
        not exist or cannot be decoded.
        """
        try:
            import olefile
            from oxmsg.domain.constants import PID_BODY, PTYP_STRING8
            from oxmsg.domain.encodings import encoding_from_codepage

            codepage = message.properties.int_prop_value(0x3FFD)  # PID_MESSAGE_CODEPAGE
            if codepage is None:
                # python-oxmsg decodes the body with the internet code page.
                codepage = message.properties.int_prop_value(0x3FDE)
            if codepage is None:
                return None
            encoding = encoding_from_codepage(codepage)
            try:
                codecs.lookup(encoding)
            except LookupError:
                # python-oxmsg names some code pages differently from Python,
                # e.g. 950 is "windows-950", which Python knows as "cp950".
                encoding = f"cp{codepage}"
            stream_name = f"__substg1.0_{PID_BODY:04X}{PTYP_STRING8:04X}"
            with olefile.OleFileIO(data) as ole:
                if not ole.exists(stream_name):
                    return None
                raw = ole.openstream(stream_name).read()
            return raw.decode(encoding, errors="replace").rstrip("\x00")
        except Exception:
            return None

    @staticmethod
    def _msg_to_rfc822_bytes(data: bytes) -> tuple[bytes, str]:
        """Project an Outlook ``.msg`` (OLE2/CFB) onto RFC 822 bytes.

        python-oxmsg reads the MAPI message; we assemble a standard
        ``email.message.EmailMessage`` from it so the ``.msg`` path shares the
        exact body, HTML, address, and attachment handling used for ``.eml``
        input.

        Returns the RFC 822 bytes and the sender display name to show when
        the projected ``From`` header does not survive parsing ("" when the
        sender has an SMTP address or there is no sender). See
        :meth:`_msg_sender_header`.

        Every string property access is guarded against
        ``UnicodeDecodeError`` (wrong codec) and ``LookupError`` (unknown
        codec, e.g. ``windows-950``).  python-oxmsg <=0.0.2 can pick the
        wrong codec for 8-bit body properties
        (`python-oxmsg#5 <https://github.com/scanny/python-oxmsg/issues/5>`_),
        and some code-page-to-codec mappings produce names Python does not
        recognise.  When the body cannot be decoded through python-oxmsg, the
        raw bytes are read from the OLE stream and decoded with the message
        code page.
        """
        if not _OXMSG_AVAILABLE:
            raise ImportError(_MSG_INSTALL_HINT) from _OXMSG_IMPORT_ERROR

        message = OxMsgMessage.load(data)
        email_message = EmailMessage()
        sender_fallback = ""

        try:
            subject = (message.subject or "").rstrip("\x00")
        except (UnicodeDecodeError, LookupError):
            subject = ""
            _log.warning("Could not decode .msg subject")
        if subject:
            email_message["Subject"] = EmailDocumentBackend._header_safe(subject)

        try:
            sender = (message.sender or "").rstrip("\x00")
        except (UnicodeDecodeError, LookupError):
            sender = ""
            _log.warning("Could not decode .msg sender")
        if sender:
            try:
                sender_name = message.properties.str_prop_value(_SENDER_NAME_PROP_ID)
                smtp_address = message.properties.str_prop_value(
                    _SENDER_SMTP_ADDRESS_PROP_ID
                )
            except (UnicodeDecodeError, LookupError):
                sender_name = smtp_address = None
                _log.warning("Could not decode .msg sender properties")
            from_value, sender_fallback = EmailDocumentBackend._msg_sender_header(
                sender, sender_name=sender_name, smtp_address=smtp_address
            )
            if from_value:
                email_message["From"] = EmailDocumentBackend._header_safe(from_value)

        # Preserve the To/Cc/Bcc split from the recipient rows so downstream
        # rendering (which shows "To" and "Cc") matches the .eml behavior.
        grouped: dict[str, list[str]] = {}
        for recipient in message.recipients:
            try:
                r_name = (recipient.name or "").rstrip("\x00")
                r_email = (recipient.email_address or "").rstrip("\x00")
                formatted = formataddr((r_name, r_email))
            except (UnicodeDecodeError, LookupError):
                _log.warning("Could not decode .msg recipient; skipping")
                continue
            if not formatted:
                continue
            rtype = recipient.properties.int_prop_value(_RECIPIENT_TYPE_PROP_ID)
            if rtype == _RECIPIENT_TYPE_CC:
                header = "Cc"
            elif rtype == _RECIPIENT_TYPE_BCC:
                header = "Bcc"
            else:
                header = "To"
            grouped.setdefault(header, []).append(formatted)
        for header in ("To", "Cc", "Bcc"):
            if grouped.get(header):
                email_message[header] = EmailDocumentBackend._header_safe(
                    ", ".join(grouped[header])
                )

        # A .msg has no Reply-To recipient rows. Received messages keep the
        # original RFC 822 headers (PidTagTransportMessageHeaders), which
        # carry Reply-To with its addresses; drafts have none.
        try:
            reply_to = next(
                (
                    value
                    for name, value in message.message_headers.items()
                    if name.lower() == "reply-to"
                ),
                "",
            ).rstrip("\x00")
        except (UnicodeDecodeError, LookupError):
            reply_to = ""
            _log.warning("Could not decode .msg transport headers")
        if reply_to:
            try:
                email_message["Reply-To"] = EmailDocumentBackend._header_safe(reply_to)
            except (AttributeError, IndexError, ValueError):
                # EmailMessage parses the value, and the standard library parser
                # raises these on some malformed addresses.
                _log.warning("Could not parse .msg Reply-To header")

        if isinstance(message.sent_date, datetime):
            email_message["Date"] = format_datetime(message.sent_date)

        try:
            plain_body = message.body
            if plain_body:
                plain_body = plain_body.rstrip("\x00")
        except (UnicodeDecodeError, LookupError):
            # Recover via OLE stream with the message code page.
            plain_body = EmailDocumentBackend._recover_msg_body(data, message)
            if plain_body:
                _log.warning(
                    "Recovered .msg body via message code page "
                    "(python-oxmsg used the wrong codec)"
                )
            else:
                _log.warning("Could not decode .msg plain-text body")
        try:
            html_body = message.html_body
            if html_body:
                html_body = html_body.rstrip("\x00")
        except (UnicodeDecodeError, LookupError):
            html_body = None
            _log.warning("Could not decode .msg HTML body")
        if plain_body:
            email_message.set_content(plain_body)
            if html_body:
                email_message.add_alternative(html_body, subtype="html")
        elif html_body:
            email_message.set_content(html_body, subtype="html")
        else:
            email_message.set_content("")

        for attachment in message.attachments:
            mime_type = (attachment.mime_type or "application/octet-stream").rstrip(
                "\x00"
            )
            maintype, _, subtype = mime_type.partition("/")
            maintype = maintype.rstrip("\x00")
            subtype = subtype.rstrip("\x00")
            try:
                filename = attachment.file_name
                if filename:
                    filename = filename.rstrip("\x00")
            except (UnicodeDecodeError, LookupError):
                filename = None
                _log.warning("Could not decode .msg attachment filename")
            email_message.add_attachment(
                b"",
                maintype=maintype or "application",
                subtype=subtype or "octet-stream",
                filename=filename,
            )

        return email_message.as_bytes(), sender_fallback

    def is_valid(self) -> bool:
        return self.valid

    @classmethod
    def supports_pagination(cls) -> bool:
        return False

    @classmethod
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.EMAIL}

    @staticmethod
    def _quote_display_name(name: str) -> str:
        """Quote a display name that would otherwise not parse back as itself.

        ``formataddr`` and ``headerregistry.Address`` apply the same rule but
        also RFC 2047 encode a non-ASCII name, which this rendering keeps as
        readable text.
        """
        if _ADDRESS_SPECIALS.search(name):
            return '"' + _ADDRESS_ESCAPES.sub(r"\\\g<0>", name) + '"'
        return name

    def _format_addresses(
        self, addresses: list[tuple[str, str]] | None, fallback: str
    ) -> str:
        if not addresses:
            return fallback

        formatted = []
        for name, email in addresses:
            name = self._header_safe(self._decode_rfc2047(name))
            if name:
                formatted.append(f"{self._quote_display_name(name)} <{email}>")
            else:
                formatted.append(email)

        return ", ".join(formatted)

    def _split_paragraphs(self, text: str) -> list[str]:
        """Split a body into paragraphs, normalising CRLF and lone CR first."""
        text = re.sub(r"\r\n|\r", "\n", text)
        return [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n+", text.strip())
            if paragraph.strip()
        ]

    def _convert_html_part(self, html: str) -> DoclingDocument:
        # The part is already decoded, but its markup can still declare the
        # original charset in a <meta> tag. The UTF-8 byte order mark makes the
        # HTML parser use UTF-8 and ignore that declaration.
        html_stream = BytesIO(html.encode("utf-8-sig"))
        in_doc = InputDocument(
            path_or_stream=html_stream,
            format=InputFormat.HTML,
            filename="email-body.html",
            backend=HTMLDocumentBackend,
        )
        html_stream.seek(0)
        backend = HTMLDocumentBackend(
            in_doc=in_doc,
            path_or_stream=html_stream,
            options=HTMLBackendOptions(add_title=False, infer_furniture=False),
        )
        return backend.convert()

    def _get_calendar_parts(self) -> list[list[Component]]:
        """Parse each calendar part of the message, inline or attached.

        The part is read from its raw bytes, because a folded line can split a
        UTF-8 character.
        """
        assert self.mail is not None

        calendar_parts: list[list[Component]] = []
        for part in self.mail.message.walk():
            if part.is_multipart() or not _is_calendar_part(part):
                continue
            try:
                text = read_calendar_text(
                    part.get_payload(decode=True), part.get_content_charset()
                )
            except DocumentLoadError as exc:
                _log.warning("Skipped a calendar part that cannot be decoded: %s", exc)
                continue
            components = parse_components(text)
            if holds_calendar(components):
                calendar_parts.append(components)
        return calendar_parts

    def _get_fallback_body(self, shown_parts: list[list[Component]]) -> str:
        assert self.mail is not None

        if not shown_parts:
            return self.mail.body
        # mailparser also puts a calendar part in its body. Drop a part only
        # when it parses to a calendar part that is added below, so that text
        # is never lost.
        other_parts = [
            text
            for text in self.mail.text_not_managed
            if parse_components(unfold_text(text)) not in shown_parts
        ]
        return _MAILPARSER_BODY_DELIMITER.join(
            self.mail.text_plain + self.mail.text_html + other_parts
        )

    def _get_body_paragraphs(
        self, shown_parts: list[list[Component]]
    ) -> list[_BodyParagraph]:
        assert self.mail is not None

        # A part being present does not mean it holds a paragraph. A
        # multipart/alternative message can carry a blank or whitespace-only
        # text/plain part beside a real text/html one, which many senders
        # generate automatically. Only return once a part has actually
        # produced text, or the fallbacks below never run and the message
        # renders with no body at all.
        if self.mail.text_plain:
            # mailparser keeps only the decoded text of each part, so the flow of a
            # part is found by its position. Without a match, the text is kept as is.
            flows = _get_plain_text_flows(self.mail.message)
            if len(flows) != len(self.mail.text_plain):
                flows = [None] * len(self.mail.text_plain)
            paragraphs: list[_BodyParagraph] = []
            for raw_text, delsp in zip(self.mail.text_plain, flows):
                text = raw_text if delsp is None else _unflow(raw_text, delsp)
                paragraphs.extend(
                    _BodyParagraph(text=paragraph, content_layer=ContentLayer.BODY)
                    for paragraph in self._split_paragraphs(text)
                )
            if paragraphs:
                return paragraphs

        if self.mail.text_html:
            paragraphs = []
            for part in self.mail.text_html:
                html_doc = self._convert_html_part(part)
                # Export each layer separately so furniture remains available
                # without becoming part of the email's default body export.
                for content_layer in (ContentLayer.BODY, ContentLayer.FURNITURE):
                    # The outer email export escapes these text items.
                    markdown = html_doc.export_to_markdown(
                        included_content_layers={content_layer},
                        escape_html=False,
                        escape_underscores=False,
                    )
                    paragraphs.extend(
                        _BodyParagraph(text=paragraph, content_layer=content_layer)
                        for paragraph in self._split_paragraphs(markdown)
                    )
            if paragraphs:
                return paragraphs

        return [
            _BodyParagraph(text=paragraph, content_layer=ContentLayer.BODY)
            for paragraph in self._split_paragraphs(
                self._get_fallback_body(shown_parts)
            )
        ]

    def _get_date_text(self) -> str:
        assert self.mail is not None

        # mailparser returns a datetime or None here, never the raw header.
        mail_date = self.mail.date
        return mail_date.isoformat() if isinstance(mail_date, datetime) else ""

    def _get_attachment_labels(self) -> list[str]:
        """Return one display label per attachment (name, optional content type).

        Only attachment metadata is surfaced; the encoded payload is never
        included, matching how ``.eml`` attachment content is excluded.

        Filenames are header-derived, so they get the same single-line treatment.
        """
        assert self.mail is not None

        labels: list[str] = []
        for index, attachment in enumerate(self.mail.attachments or []):
            filename = self._header_safe(attachment.get("filename") or "")
            if not filename:
                filename = f"attachment-{index + 1}"
            content_type = self._header_safe(attachment.get("mail_content_type") or "")
            labels.append(f"{filename} ({content_type})" if content_type else filename)
        return labels

    def convert(self) -> DoclingDocument:
        if not self.is_valid() or self.mail is None:
            raise RuntimeError(
                f"Cannot convert doc with {self.document_hash} because the backend failed to init."
            )

        # A .msg is projected onto RFC 822 for conversion, so the origin uses
        # the message/rfc822 mimetype for both inputs (DocumentOrigin only
        # accepts registered MIME types); the .msg filename fallback preserves
        # the distinction when no filename is available.
        origin = DocumentOrigin(
            filename=self.file.name or ("file.msg" if self.is_msg else "file.eml"),
            mimetype="message/rfc822",
            binary_hash=self.document_hash,
        )
        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)

        subject = (
            self._header_safe(self.mail.subject)
            if isinstance(self.mail.subject, str)
            else ""
        )
        from_text = self._format_addresses(
            self.mail.from_, fallback=self._msg_sender_fallback
        )
        to_text = self._format_addresses(self.mail.to, fallback="")
        cc_text = self._format_addresses(self.mail.cc, fallback="")
        reply_to_text = self._format_addresses(self.mail.reply_to, fallback="")
        date_text = self._get_date_text()
        calendar_parts = (
            self._get_calendar_parts()
            if self.options.parse_calendar_invitations
            else []
        )
        shown_parts, calendars = _merge_calendar_parts(calendar_parts)
        body_paragraphs = self._get_body_paragraphs(shown_parts)

        if subject:
            doc.add_title(text=subject)
        if from_text:
            doc.add_text(label=DocItemLabel.TEXT, text=f"From: {from_text}")
        if to_text:
            doc.add_text(label=DocItemLabel.TEXT, text=f"To: {to_text}")
        if cc_text:
            doc.add_text(label=DocItemLabel.TEXT, text=f"Cc: {cc_text}")
        if reply_to_text:
            doc.add_text(label=DocItemLabel.TEXT, text=f"Reply-To: {reply_to_text}")
        if date_text:
            doc.add_text(label=DocItemLabel.TEXT, text=f"Date: {date_text}")
        for body_paragraph in body_paragraphs:
            doc.add_text(
                label=DocItemLabel.TEXT,
                text=body_paragraph.text,
                content_layer=body_paragraph.content_layer,
            )

        if calendars:
            body_text = " ".join(
                " ".join(
                    paragraph.text
                    for paragraph in body_paragraphs
                    if paragraph.content_layer == ContentLayer.BODY
                ).split()
            )
            doc.add_heading(text="Calendar", level=2)
            add_calendar_components(
                doc,
                _without_repeated_descriptions(calendars, body_text),
                base_level=3,
                name_as_title=False,
            )

        if self.options.list_attachments:
            attachment_labels = self._get_attachment_labels()
            if attachment_labels:
                doc.add_heading(text="Attachments", level=2)
                attachments_group = doc.add_list_group(name="attachments")
                for label in attachment_labels:
                    doc.add_list_item(text=label, parent=attachments_group)

        return doc
