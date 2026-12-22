"""Mask personal data in ticket text, in memory, before anything is scored or exported.

Emails, phone numbers and card-like digit strings follow clear patterns and are
masked automatically. Names and addresses written in free text do not, so the
optional custom list in config.yaml covers those.

Masking is deliberately on the cautious side: a card-like number is masked even
when it fails the Luhn checksum (the client's sample card does).
"""
from __future__ import annotations

import re
from collections import Counter

DEFAULT_PLACEHOLDERS = {
    "email": "[EMAIL]",
    "phone": "[PHONE]",
    "card": "[CARD]",
    "custom": "[REDACTED]",
}

EMAIL_RE = re.compile(r"[\w.%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")

# 13-19 digits in a row, or the usual grouped layouts (4-4-4-x and 4-6-5).
CARD_RE = re.compile(
    r"(?<![0-9])(?:"
    r"[0-9]{13,19}"
    r"|[0-9]{4}[ \-][0-9]{4}[ \-][0-9]{4}[ \-][0-9]{1,7}"
    r"|[0-9]{4}[ \-][0-9]{6}[ \-][0-9]{4,5}"
    r")(?![0-9])"
)

_EXT = r"(?:\s?(?:ext\.?|extension)\s?[0-9]{1,5}|\s?x[0-9]{1,5})?"
PHONE_RE = re.compile(
    r"(?<![\w+])(?:"
    # international: +44 20 7946 0958, +1-415-555-0148
    r"\+[0-9]{1,3}[\s.\-]?(?:\([0-9]{1,4}\)[\s.\-]?)?[0-9]{1,4}(?:[\s.\-]?[0-9]{2,4}){1,4}"
    # North American: 415-555-0148, (415) 555-0148, 415.555.0148, 1 415 555 0148
    r"|(?:1[\s.\-])?(?:\([0-9]{3}\)[\s.\-]?|[0-9]{3}[\s.\-])[0-9]{3}[\s.\-][0-9]{4}"
    # ten digits in a row
    r"|[2-9][0-9]{9}"
    r")" + _EXT + r"(?![0-9])",
    re.IGNORECASE,
)


class Masker:
    """Replace emails, phones, card-like numbers and custom terms with placeholders."""

    def __init__(
        self,
        mask_emails: bool = True,
        mask_phones: bool = True,
        mask_cards: bool = True,
        custom_terms: list[str] | tuple[str, ...] = (),
        placeholders: dict[str, str] | None = None,
    ) -> None:
        self.mask_emails = mask_emails
        self.mask_phones = mask_phones
        self.mask_cards = mask_cards
        self.ph = {**DEFAULT_PLACEHOLDERS, **(placeholders or {})}
        terms = sorted({t.strip() for t in custom_terms if t and t.strip()}, key=len, reverse=True)
        self._custom_re = None
        if terms:
            body = "|".join(re.escape(t) for t in terms)
            self._custom_re = re.compile(r"(?<!\w)(?:" + body + r")(?!\w)", re.IGNORECASE)

    @classmethod
    def from_settings(cls, mapping: dict, cfg: dict) -> "Masker":
        rules = mapping.get("pii_masking_rules", {}) or {}
        return cls(
            mask_emails=bool(rules.get("mask_emails", True)),
            mask_phones=bool(rules.get("mask_phones", True)),
            mask_cards=bool(rules.get("mask_card_numbers", True)),
            custom_terms=cfg["masking"]["custom_redactions"],
            placeholders=cfg["masking"]["placeholders"],
        )

    def _sub(self, pattern: re.Pattern, token: str, kind: str, text: str, counts: Counter) -> str:
        def repl(_m: re.Match) -> str:
            counts[kind] += 1
            return token

        return pattern.sub(repl, text)

    def mask(self, text: str) -> tuple[str, Counter]:
        """Return the masked text and how many of each kind were masked."""
        counts: Counter = Counter()
        if not text:
            return text, counts
        # Order matters: emails first (they can contain digits), then cards (long
        # digit runs), then phones, then the custom list.
        if self.mask_emails:
            text = self._sub(EMAIL_RE, self.ph["email"], "email", text, counts)
        if self.mask_cards:
            text = self._sub(CARD_RE, self.ph["card"], "card", text, counts)
        if self.mask_phones:
            text = self._sub(PHONE_RE, self.ph["phone"], "phone", text, counts)
        if self._custom_re is not None:
            text = self._sub(self._custom_re, self.ph["custom"], "custom", text, counts)
        return text, counts
