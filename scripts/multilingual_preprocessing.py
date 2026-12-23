"""Experimental alternative to Mem0's English-specific BM25 preprocessing."""

import unicodedata


def make_preprocessor(original):
    """Keep the upstream Latin path and preserve text from other scripts."""

    def preprocess(text):
        if any(
            char.isalpha() and "LATIN" not in unicodedata.name(char, "")
            for char in text
        ):
            return unicodedata.normalize("NFC", text).lower()
        return original(text)

    return preprocess
