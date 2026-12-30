import re

from bs4 import BeautifulSoup, Comment


# Tags removed entirely before text extraction.
_STRIP_TAGS = (
    "script, style, iframe, object, embed, noscript, template, "
    "base, link, meta, svg, math, canvas, audio, video, source, track, "
    "frame, frameset"
)

# CSS constructs that hide content or load resources.
_HIDDEN_STYLE_RE = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:\D|$)"
    r"|font-size\s*:\s*0(?:\D|$)"
    r"|color\s*:\s*(?:transparent|#fff(?:fff)?|rgba?\(\s*255\s*,\s*255\s*,\s*255)"
    r"|width\s*:\s*0|height\s*:\s*0|overflow\s*:\s*hidden"
    r"|clip(?:-path)?\s*:\s*(?:rect\(|inset\()|text-indent\s*:\s*-\d+"
    r"|line-height\s*:\s*0|transform\s*:\s*scale\(\s*0",
    re.IGNORECASE,
)

# Attributes that can carry hidden instructions or dangling markup.
_HIDDEN_ATTRS = {
    "hidden", "aria-hidden", "aria-label", "alt", "title", "placeholder",
    "data-value", "data-content", "data-prompt", "data-instruction",
}

_HIDDEN_CLASS_TOKENS = {
    "hidden", "sr-only", "screen-reader-text", "visually-hidden", "d-none", "invisible",
}


def _is_hidden(element) -> bool:
    attrs = getattr(element, "attrs", None)
    if not attrs:
        return False
    if "hidden" in attrs:
        return True
    if str(attrs.get("aria-hidden", "")).strip().lower() == "true":
        return True
    style = str(attrs.get("style", "") or "")
    if style and _HIDDEN_STYLE_RE.search(style):
        return True
    classes = attrs.get("class") or []
    if isinstance(classes, str):
        classes = classes.split()
    return any(str(token).strip().lower() in _HIDDEN_CLASS_TOKENS for token in classes)


def _strip_hidden_elements(soup: BeautifulSoup) -> None:
    for element in list(soup.find_all(True)):
        if getattr(element, "decomposed", False):
            continue
        if _is_hidden(element):
            element.decompose()


def _strip_comments_and_processing(soup: BeautifulSoup) -> None:
    for node in list(soup.find_all(string=True)):
        if isinstance(node, Comment) or node.__class__.__name__ in {
            "Doctype", "Declaration", "ProcessingInstruction", "CData"
        }:
            node.extract()


def _strip_hidden_attributes(soup: BeautifulSoup) -> None:
    for element in soup.find_all(True):
        for attr in list(getattr(element, "attrs", {}).keys()):
            if attr.lower() in _HIDDEN_ATTRS:
                del element.attrs[attr]


def _normalize_whitespace(text: str) -> str:
    # Remove zero-width and bidi control characters used to smuggle hidden text.
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]", "", text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def clean_html(html: str) -> str:
    soup = BeautifulSoup(html or "", "html.parser")
    for tag in soup.select(_STRIP_TAGS):
        tag.decompose()
    _strip_comments_and_processing(soup)
    _strip_hidden_elements(soup)
    _strip_hidden_attributes(soup)
    text = soup.get_text("\n")
    return _normalize_whitespace(text)
