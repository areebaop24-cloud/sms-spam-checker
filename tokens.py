"""Split a message into simple tokens. The web page (index.html) uses the same rules in JavaScript."""
import re

PATTERN = re.compile(
    r"(?P<url>(?:https?://|www\.)\S+|[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|info|xyz|uk|pk|ly|link|top|club)\b\S*)"
    r"|(?P<num>[0-9]+)"
    r"|(?P<word>[a-z]+|[£$!])"
)


def tokens(text):
    out = []
    for m in PATTERN.finditer(text.lower()):
        if m.group("url"):
            out.append("_link_")
        elif m.group("num"):
            # Long numbers are often phone numbers or short codes
            out.append("_longnumber_" if len(m.group()) >= 5 else "_number_")
        else:
            out.append(m.group())
    return out
