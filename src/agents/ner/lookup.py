import logging
import re
from typing import List
from pydantic import BaseModel
from src.agents.enums import EntityLabel

# Import the dictionaries module as an alias 'db' for clean access
from src.agents.ner import dictionaries as db

logger = logging.getLogger(__name__)

class CandidateEntity(BaseModel):
    """Represents a potential entity found via dictionary lookup."""
    text: str
    label: EntityLabel
    confidence: str 
    source_match: str

'''
Result after lookup:
 [
    CandidateEntity(text="revenue", label="METRIC", confidence="High (Whitelist)"),
    CandidateEntity(text="Q3", label="DATE", confidence="High (Whitelist)")
]
'''


class LookupService:
    def __init__(self):
        # 1. Map Variables to Enums for Whitelists
        self.whitelists = {
            EntityLabel.GOVT: db.GOV_TERMS,
            EntityLabel.PRODUCT: db.PRODUCT_TERMS,
            EntityLabel.ORG: db.ORG_TERMS,
            EntityLabel.BRAND: db.BRAND_TERMS,
            EntityLabel.HUMAN: db.HUMAN_TERMS,
            EntityLabel.METRIC: db.METRIC_TERMS,
            EntityLabel.DATE: db.DATE_TERMS,
        }

        # 2. Map Variables to Enums for Graylists
        self.graylists = {
            EntityLabel.GOVT: db.GOV_GRAY_TERMS,
            EntityLabel.PRODUCT: db.PRODUCT_GRAY_TERMS,
            EntityLabel.ORG: db.ORG_GRAY_TERMS,
            EntityLabel.BRAND: db.BRAND_GRAY_TERMS,
            EntityLabel.HUMAN: db.HUMAN_GRAY_TERMS,
            EntityLabel.DATE: db.DATE_GRAY_TERMS,
        }

        # 3. Map Variables to Enums for Indicators
        self.indicators = {
            EntityLabel.ORG: db.ORG_INDICATORS,
            EntityLabel.BRAND: db.BRAND_INDICATORS,
        }

        # 4. Map Variables to Enums for Regex
        self.regex_patterns = [
            (EntityLabel.PRODUCT, db.NDC_PATTERN),
            (EntityLabel.HUMAN, db.HUMAN_PATTERN),
            (EntityLabel.DATE, db.ISO_DATE_PATTERN),
        ]

        # 5. Pre-process Blacklist for speed (set of lowercase words)
        self.blacklist = set(word.lower() for word in db.BLACKLIST_TERMS)

    def find_candidates(self, query: str) -> List[CandidateEntity]:
        candidates = []
        found_texts = set()

        # A. SCAN WHITELISTS (Case-Insensitive)
        for label, terms in self.whitelists.items():
            for term in terms:
                # Use word boundaries to avoid partial matches
                if re.search(r'\b' + re.escape(term) + r'\b', query, re.IGNORECASE):
                    self._add_candidate(candidates, found_texts, term, label, "High (Whitelist)")

        # B. SCAN GRAYLISTS (Case-Sensitive)
        for label, terms in self.graylists.items():
            for term in terms:
                # Strict string match checks capitalization
                if term in query: 
                    self._add_candidate(candidates, found_texts, term, label, "Medium (Graylist)")

        # C. SCAN PATTERNS (Regex)
        for label, pattern in self.regex_patterns:
            matches = pattern.findall(query)
            for match in matches:
                # Handle regex groups if present
                match_text = match[0] if isinstance(match, tuple) else match
                self._add_candidate(candidates, found_texts, match_text, label, "High (Pattern)")

        # D. SCAN INDICATORS (Suffixes)
        words = query.split()
        for label, cues in self.indicators.items():
            for word in words:
                clean_word = word.strip(".,")
                for cue in cues:
                     if clean_word == cue or clean_word.endswith(cue):
                         self._add_candidate(candidates, found_texts, clean_word, label, "Medium (Indicator)")

        return candidates

    def _add_candidate(self, candidates, found_texts, text, label, confidence):
        # Skip blacklisted terms
        if text.lower() in self.blacklist:
            return
        
        if text.lower() not in found_texts:
            candidates.append(CandidateEntity(
                text=text,
                label=label,
                confidence=confidence,
                source_match=confidence
            ))
            found_texts.add(text.lower())