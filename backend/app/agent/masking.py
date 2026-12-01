import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# An Indian number with +91, or a bare 10-digit mobile. The lookbehind keeps order,
# payment and tracking references intact.
_PHONE = re.compile(r"(?<![\w+-])(?:\+91[\s-]?\d{5}[\s-]?\d{5}|[6-9]\d{4}[\s-]?\d{5})(?!\w)")


def mask_pii(text: str) -> str:
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", text))
