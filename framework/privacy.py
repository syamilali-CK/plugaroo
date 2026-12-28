"""Protecting customer data that gets saved.

- Card numbers are masked before anything is saved: chats, specialists' memory, traces, tasks and
  tickets keep only the last 4 digits, and security codes (CVV) are removed. The placeholder says
  the number was removed after it was sent, so an agent reading a saved chat later doesn't think
  the customer only gave 4 digits. The model still reads what the customer typed while the conversation runs. Replies are
  masked before the customer sees them, so the bot never shows a full card number either.
- With AGENT_DATA_KEY set, saved text is encrypted (Fernet: AES with a tamper check). Data saved
  before that stays readable; `python manage_data.py encrypt` encrypts it too. Without the key,
  encrypted data can't be read at all, so keep it safe and backed up.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

PREFIX = "enc1:"  # marks encrypted text, so unencrypted data from before still reads


class DataKeyError(RuntimeError):
    """AGENT_DATA_KEY is missing, invalid, or not the key the data was saved with."""


# --- Card numbers --------------------------------------------------------------------------------

# 13 to 19 digits, optionally split by single spaces or dashes, starting like a card does (2-6).
_CARD = re.compile(r"(?<!\d)[2-6](?:[ -]?\d){12,18}(?!\d)")
_CODE = re.compile(r"(?i)\b(cvv2?|cvc2?|csc|security code)\b([^\d\n]{0,12})\d{3,4}\b")


def _luhn(digits: str) -> bool:
    """The checksum every card number passes; random numbers fail it 9 times in 10."""
    total = 0
    for i, c in enumerate(reversed(digits)):
        n = int(c) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


SAVED = "[full card number removed when saved, ending {}]"
SHOWN = "[card ending {}]"  # in replies to the customer


def mask_cards(text: str, placeholder: str = SAVED) -> str:
    """Replace card numbers with their last 4 digits, and remove security codes."""
    if not text:
        return text

    def replace(match: re.Match) -> str:
        digits = re.sub(r"\D", "", match.group())
        # Over 16 digits: maybe a card number with more digits after it, e.g. the expiry date.
        for length in [len(digits)] + ([16, 15] if len(digits) > 16 else []):
            if _luhn(digits[:length]):
                return placeholder.format(digits[length - 4:length])
        return match.group()

    return _CODE.sub(r"\1\2[removed]", _CARD.sub(replace, text))


def mask(value):
    """mask_cards on every string inside messages, leaving signatures alone."""
    if isinstance(value, str):
        return mask_cards(value)
    if isinstance(value, list):
        return [mask(v) for v in value]
    if isinstance(value, dict):  # "signature" / "data": Claude's sealed reasoning, not text
        return {k: v if k in ("signature", "data") else mask(v) for k, v in value.items()}
    return value


# --- Encryption ----------------------------------------------------------------------------------

def _keys() -> str:
    return os.getenv("AGENT_DATA_KEY", "").strip()


def encryption_on() -> bool:
    return bool(_keys())


@lru_cache(maxsize=4)
def _fernet(keys: str):
    from cryptography.fernet import Fernet, MultiFernet  # only loaded when encryption is on

    try:
        # Several keys, comma-separated: the first encrypts, any of them decrypts (to change keys).
        return MultiFernet([Fernet(k.strip()) for k in keys.split(",") if k.strip()])
    except ValueError as e:
        raise DataKeyError("AGENT_DATA_KEY is not a valid key. Make one with: python manage_data.py new-key") from e


def seal(text: str | None) -> str | None:
    """Encrypt text for saving, if AGENT_DATA_KEY is set."""
    keys = _keys()
    if not text or not keys:
        return text
    return PREFIX + _fernet(keys).encrypt(text.encode()).decode()


def unseal(text):
    """Decrypt text saved by seal(); anything else comes back unchanged."""
    if not isinstance(text, str) or not text.startswith(PREFIX):
        return text
    keys = _keys()
    if not keys:
        raise DataKeyError("This data is encrypted: set AGENT_DATA_KEY to the key it was saved with")
    from cryptography.fernet import InvalidToken

    try:
        return _fernet(keys).decrypt(text[len(PREFIX):].encode()).decode()
    except InvalidToken:
        raise DataKeyError("AGENT_DATA_KEY doesn't match the key this data was saved with") from None


def protect(text: str | None) -> str | None:
    """What to save for customer text: card numbers masked, then encrypted."""
    return seal(mask_cards(text)) if text else text


def new_key() -> str:
    from cryptography.fernet import Fernet

    return Fernet.generate_key().decode()
