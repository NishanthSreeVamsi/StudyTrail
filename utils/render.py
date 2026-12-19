"""Make model output safe to render as markdown."""
import re

_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_IMAGE_REF = re.compile(r"!\[([^\]]*)\]\[[^\]]*\]")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")


def safe_md(text: str | None) -> str:
    """Remove markdown images (a data-exfiltration channel: the browser fetches the URL) and
    turn links into plain text. Model output should never make the viewer's browser call out."""
    if not text:
        return ""
    text = _IMAGE.sub(r"\1", text)
    text = _IMAGE_REF.sub(r"\1", text)
    return _LINK.sub(r"\1", text)
