"""Medical dictionary lookup for OCR post-correction.

Loads TSV/TXT term lists (e.g. from omni-medical-dictionaries via
OMNI_DICT_PATH). Correction uses rapidfuzz when available, else difflib.
Medical abbreviations and short words are never "corrected".
"""
from __future__ import annotations
import difflib, os
from pathlib import Path

ABBREVIATIONS = {"BP","ORIF","DHS","MRI","CT","ECG","ICU","IV","IM","PO","PRN","BID","TID","QID","WBC","RBC","Hb","CRP","ESR","ROM","ACL","PCL","THR","TKR"}

class MedicalDictionary:
    def __init__(self, terms=None):
        self.terms = set(terms or [])
    @classmethod
    def from_path(cls, path=None):
        path = Path(path or os.environ.get("OMNI_DICT_PATH", ""))
        terms = set()
        if path.is_dir():
            files = list(path.rglob("*.tsv")) + list(path.rglob("*.txt"))
        elif path.is_file():
            files = [path]
        else:
            files = []
        for f in files:
            for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
                term = line.split("\t")[0].strip()
                if term:
                    terms.add(term)
        return cls(terms)
    def correct(self, word, cutoff=0.85):
        if len(word) < 4 or word.upper() in ABBREVIATIONS or word in self.terms:
            return word
        try:
            from rapidfuzz import process
            hit = process.extractOne(word, self.terms, score_cutoff=cutoff * 100)
            return hit[0] if hit else word
        except ImportError:
            hits = difflib.get_close_matches(word, self.terms, n=1, cutoff=cutoff)
            return hits[0] if hits else word
