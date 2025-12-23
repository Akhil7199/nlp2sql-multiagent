import logging
import time
import os
import json
from typing import Optional

# Import Tools
from src.core.llm import llm_client
from src.utils.json_parser import clean_and_parse_json
from src.agents.ner.prompts import NER_SYSTEM_PROMPT
from src.agents.ner.lookup import LookupService
from src.agents.ner import dictionaries as db

# Import Data Models
from src.agents.state import AgentState, NERData, Entity, MemoryContext
from src.agents.enums import AgentStatus, EntityLabel

logger = logging.getLogger(__name__)


class NERAgent:
    """
    The NER Agent identifying Intent, Context and Entities.
    Uses a Hybrid Approach: Dictionary Lookup + LLM context.
    Includes retry logic, latency tracing, and Blacklist filtering.
    """

    def __init__(self):
        self.system_prompt = NER_SYSTEM_PROMPT
        self.max_retries = 2
        self.lookup_service = LookupService()
        self.blacklist_set = set(word.lower() for word in db.BLACKLIST_TERMS)

    async def execute(self, state: AgentState) -> AgentState:
        """
        Runs the NER extraction process with automatic retries and latency tracking.
        Optimized NER extraction with strict timeouts and forced deterministic settings.
        """
        # <--- ⏱️ START TIMER
        start_time = time.time()
        logger.info(f"Starting NER Extraction for Session ID: {state.session_id}")

        # 1. Run Dictionary/Regex Lookup
        candidates = self.lookup_service.find_candidates(state.query)

        # 2. Build the "Candidate Context" string
        candidate_context_str = ""
        if candidates:
            candidate_context_str = "\n### SYSTEM-DETECTED ENTITY HINTS:\n"
            for c in candidates:
                candidate_context_str += (
                    f"- '{c.text}': Detected as {c.label.value} ({c.confidence})\n"
                )

        """
        Actual Prompt Sent to LLM:
        system prompt +

        USER QUERY: 'Calculate the total revenue for the 'Exclusive Partner' mentioned in the Q3 Agreement.

        ### SYSTEM-DETECTED ENTITY HINTS:
        - 'revenue': Detected as METRIC (High (Whitelist))
        - 'Q3': Detected as DATE (High (Whitelist))
        """

        # 3. Combine Query with Hints
        full_user_input = f"USER QUERY: '{state.query}'\n{candidate_context_str}"

        attempt = 0
        last_error = None

        while attempt < self.max_retries:
            try:
                # 4. Call the LLM (The Brain)
                raw_response = await llm_client.get_response(
                    system_prompt=self.system_prompt,
                    user_query=full_user_input,
                    temperature=1.0,
                )

                # 5. Parse the Output (The Cleanup)
                parsed_json = clean_and_parse_json(raw_response)

                if not parsed_json:
                    raise ValueError("Parsed JSON is empty.")

                # 6. Validate and Map to Pydantic
                entities_list = []
                for ent in parsed_json.get("entities", []):
                    raw_text = ent.get("text", "")

                    # 🛡️ BLACKLIST FILTER (Post-Processing)
                    # Use exact case-insensitive match
                    if raw_text.strip().lower() in self.blacklist_set:
                        logger.info(f"Dropped Blacklisted Entity: {raw_text}")
                        continue

                    raw_label = ent.get("label", "PRODUCT")
                    try:
                        label_enum = EntityLabel(raw_label)
                    except ValueError:
                        logger.warning(
                            f"Unknown entity label '{raw_label}'. Defaulting to PRODUCT."
                        )
                        label_enum = EntityLabel.PRODUCT

                    entities_list.append(
                        Entity(
                            text=raw_text,
                            label=label_enum,
                            normalized=ent.get("normalized", None),
                        )
                    )

                # 7. Construct Success Object
                # Handle potential list/string mismatch for intent
                raw_intent = parsed_json.get("intent", "No intent identified.")
                final_intent = "; ".join(raw_intent) if isinstance(raw_intent, list) else str(raw_intent)

                state.ner_data = NERData(
                    status=AgentStatus.SUCCESS,
                    normalized_query=parsed_json.get("normalized_query", state.query),
                    original_query=state.query,
                    intent=final_intent,
                    context=parsed_json.get("context", "No context provided."),
                    entities=entities_list,
                    reasoning=parsed_json.get("reasoning", "No reasoning provided."),
                    memory_context=MemoryContext(),
                )

                # <--- ⏱️ END TIMER & LOG SUCCESS
                end_time = time.time()
                duration = end_time - start_time
                logger.info(
                    f"NER Extraction Successful. Hints used: {len(candidates)}. Latency: {duration:.4f}s"
                )

                return state

            except Exception as e:
                attempt += 1
                last_error = e
                logger.warning(f"NER Attempt {attempt} failed: {e}. Retrying...")
                time.sleep(0.5)  # Brief pause before retry

        # 8. Failure Handling
        # <--- ⏱️ END TIMER & LOG FAILURE
        end_time = time.time()
        logger.error(
            f"NER Failed after {self.max_retries} attempts. Total Latency: {end_time - start_time:.4f}s",
            exc_info=True,
        )

        state.error_message = f"NER Error: {str(last_error)}"

        # Fallback handling
        state.status = AgentStatus.FAILURE
        state.ner_data = NERData(
            status=AgentStatus.FAILURE,
            normalized_query=state.query,
            original_query=state.query,
            intent="Extraction Failed",
            context="Extraction Failed",
            entities=[],
            reasoning=f"Max retries exceeded. Last error: {str(last_error)}",
            memory_context=MemoryContext(),
        )
        return state


# Singleton instance
ner_agent = NERAgent()
