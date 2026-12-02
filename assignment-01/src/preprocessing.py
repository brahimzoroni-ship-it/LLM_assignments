"""Conservative text preprocessing for LLM data pipelines   (Part A)

Policy you must implement (document any change in your report):

    1. Strip HTML            -> keep the visible text only
    2. Unicode normalization -> NFC  (NOT NFKC -- explain why in your notebook)
    3. Whitespace            -> collapse runs of whitespace into ONE space
    4. Never touched         -> punctuation, capitalization, stop words, word order

Run the tests for this part with:   pytest tests/test_preprocessing.py
"""

from __future__ import annotations

import re
import unicodedata
from html.parser import HTMLParser
from typing import Iterable, Optional

UNICODE_FORM = "NFC"


# --------------------------------------------------------------------------
# TODO 1 -- Unicode
# --------------------------------------------------------------------------
def normalize_unicode(text: str) -> str:
    """Return `text` in NFC form.   (= notebook 01, exercise 1.1)

    Hint: unicodedata.normalize(form, text). Try it on "e\\u0301" vs "\\u00e9".
    """
    return unicodedata.normalize(UNICODE_FORM, text)


# --------------------------------------------------------------------------
# TODO 2 -- HTML
# --------------------------------------------------------------------------
# Block-level tags start a new "line" of text, so we emit a space around them.
# Inline tags (<b>, <i>, <a>, <span> ...) emit nothing, so "<b>very</b>." stays "very.".
BLOCK_TAGS = {
    "p", "div", "br", "li", "ul", "ol", "tr", "td", "th", "table", "section",
    "article", "header", "footer", "nav", "aside", "blockquote", "pre", "hr",
    "h1", "h2", "h3", "h4", "h5", "h6", "dl", "dt", "dd", "form", "fieldset",
    "figure", "figcaption", "main", "title", "head", "body", "html",
}
SKIP_TAGS = {"script", "style"}   # their content is code, not visible text


class _TextExtractor(HTMLParser):
    """Collect the visible text of an HTML fragment."""

    def __init__(self) -> None:
        # convert_charrefs=True: the parser decodes &amp;, &copy;, &nbsp; ... for us,
        # and it does so on TEXT nodes only (so "&lt;p&gt;" can never be mistaken for a tag).
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0      # > 0 while we are inside <script> / <style>

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self._skip_depth += 1
        elif tag in BLOCK_TAGS:
            self._parts.append(" ")

    def handle_startendtag(self, tag, attrs):      # <br/>
        if tag in BLOCK_TAGS:
            self._parts.append(" ")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in BLOCK_TAGS:
            self._parts.append(" ")

    def handle_data(self, data):
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def remove_html(text: str) -> str:
    """Remove HTML tags and return the visible text.   (= notebook 01, exercise 1.3: complete the
    TextExtractor class there, then move it into this file)

    Requirements (all covered by the tests):
      * tags and their attributes disappear
      * HTML entities are decoded:  &amp; -> &    &lt; -> <    &nbsp; -> space
      * <script> and <style> CONTENT is dropped (it is not visible text)
      * block-level tags (<p>, <div>, <br>, <li> ...) separate text with a space
      * inline tags (<b>, <i>, <a> ...) must NOT add a space:
            "This is <b>very</b>."  ->  "This is very."
      * "5 &lt; 10" is TEXT, not a tag -- it must survive as "5 < 10"

    Hints:
      * Quick-and-dirty regexes (re.sub(r"<[^>]+>", " ", text)) will fail
        several tests. Think about WHY.
      * Python's standard library has html.parser.HTMLParser. Subclass it and
        override handle_starttag / handle_endtag / handle_data.
        Create it with HTMLParser(convert_charrefs=True) so entities are
        decoded for you.
      * Order matters: decode entities AFTER removing tags, never before.
    """
    extractor = _TextExtractor()
    extractor.feed(text)
    extractor.close()
    return extractor.get_text()


# --------------------------------------------------------------------------
# TODO 3 -- Whitespace
# --------------------------------------------------------------------------
def normalize_whitespace(text: str) -> str:
    """Strip both ends and replace every run of whitespace by one space.   (= notebook 01, exercise 1.2)

    Hint: in Python, the regex \\s already matches tabs, newlines AND the
    non-breaking space \\xa0 for str patterns.
    """
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------
# TODO 4 -- One document
# --------------------------------------------------------------------------
def preprocess_text(text: Optional[str]) -> str:
    """Complete conservative pipeline for ONE document.

    * None or any non-string value -> "" (missing record)
    * Apply: remove_html -> normalize_unicode -> normalize_whitespace
      (write a comment explaining why you chose this order)
    * Must be idempotent: preprocess_text(preprocess_text(x)) == preprocess_text(x)
    """
    if not isinstance(text, str):
        return ""
    # Order: (1) HTML first, because entity decoding (&nbsp; -> \xa0, &eacute; -> é) and tag
    # removal can create new whitespace / composed characters; (2) Unicode NFC next, so that
    # characters coming from entities or decomposed input are in canonical form; (3) whitespace
    # last, so it cleans up everything the two previous steps left behind (block-tag spaces,
    # \xa0 from &nbsp;, stray newlines).
    text = remove_html(text)
    text = normalize_unicode(text)
    return normalize_whitespace(text)


# --------------------------------------------------------------------------
# TODO 5 -- Corpus level
# --------------------------------------------------------------------------
def drop_empty(documents: Iterable[Optional[str]]) -> list[str]:
    """Remove None, non-string and blank (whitespace-only) documents."""
    return [d for d in documents if isinstance(d, str) and d.strip()]


def remove_duplicates(documents: list[str]) -> list[str]:
    """Remove EXACT duplicates, keep the FIRST occurrence, preserve order.   (= notebook 01, exercise 1.4)

    Hint: a `set` of already-seen documents gives O(n). Do not call
    list(set(documents)) -- sets do not preserve order.
    """
    seen: set[str] = set()
    unique: list[str] = []
    for doc in documents:
        if doc not in seen:
            seen.add(doc)
            unique.append(doc)
    return unique


def preprocess_corpus(documents: Iterable[Optional[str]]) -> tuple[list[str], dict]:
    """Run the whole pipeline on a corpus and report what happened.

    Steps: clean every document -> drop empty -> drop exact duplicates.
    (Duplicates are detected AFTER cleaning: "Hello  world" == "Hello world".)

    Return (clean_documents, stats) where stats has exactly these keys:
        n_input, n_empty_removed, n_duplicates_removed, n_output
    """
    documents = list(documents)
    cleaned = [preprocess_text(d) for d in documents]
    non_empty = drop_empty(cleaned)
    unique = remove_duplicates(non_empty)
    stats = {
        "n_input": len(documents),
        "n_empty_removed": len(cleaned) - len(non_empty),
        "n_duplicates_removed": len(non_empty) - len(unique),
        "n_output": len(unique),
    }
    return unique, stats


# --------------------------------------------------------------------------
# PROVIDED (do not modify): the "classic NLP" pipeline used in Task A.3 so
# you can compare it with your conservative pipeline.
# --------------------------------------------------------------------------
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am",
    "i", "me", "my", "you", "he", "she", "it", "we", "they",
    "of", "to", "in", "on", "at", "and", "or", "but", "not", "no",
    "this", "that", "do", "does", "did", "for", "with",
}


def aggressive_normalize(text: str) -> str:
    """Lowercase + remove punctuation + remove stop words."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(w for w in text.split() if w not in STOP_WORDS)
