"""Word-by-word dictionary post-correction with an audit trail for HITL."""
from __future__ import annotations
import re

class DictionaryCorrector:
    def __init__(self, dictionary):
        self.dictionary = dictionary
    def correct_text(self, text):
        corrections = []
        def repl(m):
            word = m.group(0)
            fixed = self.dictionary.correct(word)
            if fixed != word:
                corrections.append({"from": word, "to": fixed})
            return fixed
        return re.sub(r"[A-Za-z\u0600-\u06FF]+", repl, text), corrections
