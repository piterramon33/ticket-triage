"""Remove personal data before a ticket leaves the machine or is stored for training.

Card numbers are matched with the Luhn checksum, so an order number of the same
length is left alone. This is a safety net, not a guarantee: names and street
addresses in free text are not detected.
"""

from __future__ import annotations

import re

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,4})?\b")
# A phone needs a leading + or separators between groups: a bare run of digits
# is far more often an order or tracking number, which an agent needs to see.
_PHONE = re.compile(r"(?<![\w#])(?:\+\d[\d ()-]{6,}\d|\(?\d{2,4}\)?[ -]\d{2,4}[ -]\d{2,4}(?:[ -]\d{2,4})?)\b")


def _luhn(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def mask_cards(text: str) -> str:
    """Card numbers are never stored, even inside the support tool itself."""
    def card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group())
        return f"[card ending {digits[-4:]}]" if 13 <= len(digits) <= 19 and _luhn(digits) else match.group()

    return _CARD.sub(card, text)


def redact(text: str) -> tuple[str, list[str]]:
    """Returns the cleaned text and the kinds of data removed."""
    found: list[str] = []

    def card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            found.append("card")
            return "[card]"
        return match.group()

    def mark(kind: str):
        def replace(match: re.Match[str]) -> str:
            found.append(kind)
            return f"[{kind}]"
        return replace

    text = _EMAIL.sub(mark("email"), text)
    text = _CARD.sub(card, text)
    text = _IBAN.sub(mark("iban"), text)
    text = _PHONE.sub(mark("phone"), text)
    return text, sorted(set(found))
