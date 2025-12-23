import json
import re
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

def clean_and_parse_json(llm_output: str) -> Dict[str, Any]:
    """
    Robustly parses JSON from an LLM response, handling markdown fences,
    unquoted control characters, and leading/trailing junk.
    """
    if not llm_output:
        return {}

    try:
        # 1. Remove markdown code blocks
        cleaned_text = re.sub(r"```json\s*", "", llm_output, flags=re.IGNORECASE)
        cleaned_text = re.sub(r"```", "", cleaned_text)
        
        # 2. STRATEGIC FIX: Handle Control Characters
        # This replaces actual newlines/tabs inside JSON strings with spaces
        # preventing the 'Invalid control character' error.
        cleaned_text = re.sub(r"[\x00-\x1F\x7F]", " ", cleaned_text)
        
        # 3. Strip whitespace
        cleaned_text = cleaned_text.strip()
        
        # 4. Attempt Parse
        return json.loads(cleaned_text)

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON from LLM output: {e}")
        # Log a snippet for debugging char location
        logger.debug(f"Error context: {cleaned_text[max(0, e.pos-20):e.pos+20]}")
        return {}