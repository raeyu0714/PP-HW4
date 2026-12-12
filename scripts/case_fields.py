"""Safe field replacement for generated benchmark cases."""
import re


def set_optional_field(text, key, value):
    """Set a case field when present, or append it when the starter omits it."""
    pat = r'(?im)(?<![\w])(' + re.escape(key) + r'["\']?\s*(?:[:=]\s*|\s+))([^\s,#;}]+)'
    text, count = re.subn(pat, lambda match: match.group(1) + str(value), text)
    if count > 1:
        raise ValueError(f'expected at most one {key} field, got {count}')
    if count == 0:
        text = text.rstrip() + f'\n{key}={value}\n'
    return text