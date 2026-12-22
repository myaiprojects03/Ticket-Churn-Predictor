"""Decode messy exports and turn ticket text into clean plain text."""
from __future__ import annotations

import re
import warnings

import chardet
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

# ------------------------------------------------------------------ encoding

_CONFIDENT_FOREIGN = 0.90
_WESTERN = {"ascii", "utf-8", "utf-8-sig", "windows-1252", "cp1252", "iso-8859-1", "latin-1", "iso-8859-2"}


def decode_bytes(raw: bytes) -> tuple[str, str]:
    """Decode an export file. Returns (text, encoding used).

    Order: byte-order marks, strict UTF-8, UTF-16 without a mark, a confident
    chardet guess for anything unusual, strict Windows-1252, then Latin-1 so the
    file always loads (nothing is silently dropped).
    """
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8"), "utf-8-sig"
    if raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return raw.decode("utf-32"), "utf-32"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    # UTF-16 exported without a byte-order mark. Checked before UTF-8 because NUL
    # bytes are legal UTF-8, so such a file would otherwise "decode" as garbage.
    head = raw[:400]
    if head and head.count(b"\x00") > len(head) * 0.2:
        even_nuls = head[0::2].count(b"\x00")
        odd_nuls = head[1::2].count(b"\x00")
        for enc in ("utf-16-le", "utf-16-be") if odd_nuls >= even_nuls else ("utf-16-be", "utf-16-le"):
            try:
                return raw.decode(enc), enc
            except UnicodeDecodeError:
                continue
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    guess = chardet.detect(raw[:200_000]) or {}
    name = (guess.get("encoding") or "").lower()
    if name and name not in _WESTERN and (guess.get("confidence") or 0) >= _CONFIDENT_FOREIGN:
        try:
            return raw.decode(name), name
        except (UnicodeDecodeError, LookupError):
            pass
    try:
        return raw.decode("cp1252"), "cp1252"
    except UnicodeDecodeError:
        return raw.decode("latin-1"), "latin-1"


_MOJIBAKE_MARKERS = ("\u00e2\u20ac", "\u00c3", "\u00c2")  # "â€", "Ã", "Â"


def fix_mojibake(text: str) -> tuple[str, bool]:
    """Repair UTF-8 text that was decoded as Windows-1252 (e.g. 'â€”' for an em dash)."""
    if not any(m in text for m in _MOJIBAKE_MARKERS):
        return text, False
    try:
        fixed = text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text, False
    if "\ufffd" in fixed:
        return text, False
    return fixed, fixed != text


# ---------------------------------------------------------------------- HTML

_BREAK_RE = re.compile(r"(?i)<\s*br\s*/?\s*>|</\s*(?:p|div|li|tr|h[1-6]|blockquote)\s*>")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\u2060\ufeff]")
_SPACE_RE = re.compile(r"\s+")


def strip_html(text: str) -> tuple[str, bool]:
    """Remove HTML tags and entities. Returns (plain text, whether markup was found)."""
    if "<" not in text and "&" not in text:
        return text, False
    prepared = _BREAK_RE.sub("\n", text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MarkupResemblesLocatorWarning)
        soup = BeautifulSoup(prepared, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    plain = soup.get_text("")
    return plain, plain != text


def clean_text(value: object) -> tuple[str, dict]:
    """Full text clean-up: mojibake, HTML, control characters, whitespace.

    Returns (clean text, flags) where flags say what was repaired.
    """
    if value is None:
        return "", {}
    text = str(value)
    flags: dict = {}
    text, fixed = fix_mojibake(text)
    if fixed:
        flags["mojibake"] = True
    text, had_html = strip_html(text)
    if had_html:
        flags["html"] = True
    text = text.replace("\u00a0", " ")
    text = _CTRL_RE.sub("", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text, flags
