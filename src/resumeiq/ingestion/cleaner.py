from __future__ import annotations

import re
import unicodedata

# FontAwesome / LaTeX icon-font escape tokens observed in PDF text streams
_ICON_TOKEN_RE = re.compile(r"(?:^|\s)/(?:ne|gtb|envel|phone|map|link|home|cal|dot|fa[a-z0-9\-]*)\b", re.I)
_PUA_RE = re.compile(r"[\ue000-\uf8ff\uf000-\uffff]")
_DECORATIVE_RE = re.compile(r"[#*•◆▪▸►\-–—_=~]{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_ORDINAL_GAP_RE = re.compile(r"\b(\d+)\s+(st|nd|rd|th)\b", re.I)


def sanitize_text(text: str) -> str:
    """Normalize unicode, strip PDF icon glyphs, and clean noisy spacing while keeping lines."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    # Common PDF ligatures
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")
    text = _PUA_RE.sub(" ", text)
    text = _ICON_TOKEN_RE.sub(" ", text)
    text = _DECORATIVE_RE.sub(" ", text)
    # Rejoin split ordinals produced by word-box PDFs (e.g., "2 nd semester" -> "2nd semester")
    text = _ORDINAL_GAP_RE.sub(r"\1\2", text)

    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = _MULTI_SPACE_RE.sub(" ", raw_line).strip()
        if line:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def flatten_for_embedding(text: str) -> str:
    return re.sub(r"\s+", " ", sanitize_text(text)).strip()
