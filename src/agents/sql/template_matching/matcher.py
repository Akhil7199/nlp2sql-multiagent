# src/agents/sql/template_matching/matcher.py
"""
Template Matching Service with Smart Dimension Validation
Prevents templates from matching when they lack required dimensions (e.g., PBM, channel)

Updated: December 2024
- Added dimension validation to prevent template mismatches
- Applies penalties when query requires dimensions (PBM, channel, brand-level) that template doesn't support
"""

from typing import Dict, List, Optional, Any
import logging
from sentence_transformers import SentenceTransformer

from src.agents.sql.schemas import TemplateMatch
from src.agents.sql.config import get_sql_settings
from src.core.vector_store import VectorStore

logger = logging.getLogger(__name__)


class TemplateMatchingService:
    """
    Template matching service using vector similarity + scoring
    with smart dimension validation
    """

    def __init__(
        self,
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        index_name: Optional[str] = None,
        embedding_model: Optional[str] = None,
        similarity_weight: float = 0.50,
        intent_weight: float = 0.25,
        entity_weight: float = 0.25,
        min_confidence: float = 0.70,  # Lowered from 0.75 to 0.70
        missing_entity_penalty: float = 0.05,
    ):
        """
        Initialize template matching service

        Args:
            endpoint: Azure Search endpoint (loads from config if not provided)
            api_key: Azure Search API key (loads from config if not provided)
            index_name: Azure Search index name (loads from config if not provided)
            embedding_model: Embedding model name (loads from config if not provided)
            similarity_weight: Weight for semantic similarity (default: 0.50)
            intent_weight: Weight for intent match (default: 0.25)
            entity_weight: Weight for entity coverage (default: 0.25)
            min_confidence: Minimum confidence threshold (default: 0.70)
            missing_entity_penalty: Penalty per missing entity (default: 0.05)
        """
        self.similarity_weight = similarity_weight
        self.intent_weight = intent_weight
        self.entity_weight = entity_weight
        self.min_confidence = min_confidence
        self.missing_entity_penalty = missing_entity_penalty

        # Get settings
        settings = get_sql_settings()

        # Use provided values or fall back to settings
        endpoint = endpoint or settings.SQL_AZURE_SEARCH_ENDPOINT
        api_key = api_key or settings.SQL_AZURE_SEARCH_KEY
        index_name = index_name or settings.SQL_AZURE_SEARCH_INDEX_NAME
        embedding_model = embedding_model or settings.SQL_EMBEDDING_MODEL

        # Initialize vector store with all required parameters
        self.vector_store = VectorStore(
            endpoint=endpoint,
            index_name=index_name,
            api_key=api_key,
            embedding_model=embedding_model,
            dimensions=settings.SQL_VECTOR_DIMENSIONS,
        )

        # Initialize embedding model
        self.embedding_model = SentenceTransformer(embedding_model)

        logger.info("Template matching service initialized")
        print(f"🎯 MATCHER CONFIG:")
        print(f"   Similarity weight: {similarity_weight}")
        print(f"   Intent weight: {intent_weight}")
        print(f"   Entity weight: {entity_weight}")
        print(f"   Min confidence: {min_confidence}")
        print(f"   Missing entity penalty: {missing_entity_penalty}")

    def search_templates(
        self, query: str, top_k: int = 5, min_similarity: float = 0.5
    ) -> List[TemplateMatch]:
        """
        Search for matching templates

        Args:
            query: Query text
            top_k: Number of results to return
            min_similarity: Minimum similarity threshold

        Returns:
            List of template matches
        """
        # Search vector store
        results = self.vector_store.search(
            query=query, top_k=top_k, min_similarity=min_similarity
        )

        # Convert to TemplateMatch objects
        matches = []
        for result in results:
            match = TemplateMatch(
                template_id=result["template_id"],
                confidence=result["similarity_score"],
                method="template",
                similarity_score=result["similarity_score"],
                intent_score=1.0,  # Placeholder
                entity_score=1.0,  # Placeholder
                missing_entities=[],
            )
            matches.append(match)

        return matches

    def match(
        self, query: str, intent: Optional[str], entities: Dict[str, List[str]]
    ) -> TemplateMatch:
        """
        Match query to best template using hybrid scoring

        Args:
            query: Normalized query string from NER
            intent: Detected intent from NER (e.g., "aggregation")
            entities: Extracted entities by type from NER

        Returns:
            TemplateMatch with confidence score and metadata
        """
        print(f"\n🎯 TEMPLATE MATCHING:")
        print(f"   Query: '{query[:80]}...'")
        print(f"   Intent: {intent[:80] if intent else None}...")
        print(f"   Entities: {list(entities.keys())}")

        logger.info(f"Matching query: '{query[:50]}...'")
        logger.info(f"  Intent: {intent}")
        logger.info(f"  Entities: {entities}")

        # Stage 1: Vector search for candidates
        candidates = self._search_candidates(query, intent)

        if not candidates:
            logger.warning("No template candidates found")
            print("   ❌ No template candidates found")
            return self._create_no_match_result()

        print(f"   ✅ Found {len(candidates)} candidates")
        logger.info(f"Found {len(candidates)} candidate templates")

        # Stage 2: Score each candidate
        best_match = None
        best_score = 0.0

        for i, candidate in enumerate(candidates, 1):
            score = self._score_template(
                candidate=candidate, query=query, intent=intent, entities=entities
            )

            print(f"\n   📊 Candidate {i}: {candidate['template_id']}")
            print(
                f"      Vector similarity: {score['similarity_score']:.4f} (weight: {self.similarity_weight}) = {score['similarity_score'] * self.similarity_weight:.4f}"
            )
            print(
                f"      Intent match: {score['intent_score']:.4f} (weight: {self.intent_weight}) = {score['intent_score'] * self.intent_weight:.4f}"
            )
            print(
                f"      Entity coverage: {score['entity_score']:.4f} (weight: {self.entity_weight}) = {score['entity_score'] * self.entity_weight:.4f}"
            )
            print(
                f"      Penalty: {score['penalty']:.4f} ({len(score['missing_entities'])} missing × {self.missing_entity_penalty})"
            )

            # Show dimension validation penalty if applied
            if score.get("dimension_penalty", 0) > 0:
                print(
                    f"      🚫 Dimension penalty: {score['dimension_penalty']:.4f} (missing required dimensions)"
                )

            print(
                f"      FINAL: {score['final_confidence']:.4f} ({score['final_confidence'] * 100:.2f}%)"
            )

            if score["missing_entities"]:
                print(f"      Missing entities: {score['missing_entities']}")

            logger.debug(
                f"  Template {candidate['template_id']}: "
                f"{score['final_confidence']:.2%} confidence"
            )

            if score["final_confidence"] > best_score:
                best_score = score["final_confidence"]
                best_match = (candidate, score)

        # Check if best match meets threshold
        if best_score < self.min_confidence:
            print(
                f"\n   ⚠️  Best match below threshold: {best_score:.4f} < {self.min_confidence:.4f}"
            )
            logger.warning(
                f"Best match {best_match[0]['template_id']} "
                f"below threshold: {best_score:.2%} < {self.min_confidence:.2%}"
            )
            return self._create_low_confidence_match(best_match[0], best_match[1])

        # Return successful match
        template, score = best_match
        print(
            f"\n   ✅ MATCHED: {template['template_id']} ({score['final_confidence'] * 100:.2f}%)"
        )
        logger.info(
            f"✅ Matched template {template['template_id']} "
            f"with {score['final_confidence']:.2%} confidence"
        )

        return TemplateMatch(
            template_id=template["template_id"],
            confidence=score["final_confidence"],
            method="template",
            similarity_score=score["similarity_score"],
            intent_score=score["intent_score"],
            entity_score=score["entity_score"],
            missing_entities=score["missing_entities"],
        )

    def _search_candidates(
        self, query: str, intent: Optional[str]
    ) -> List[Dict[str, Any]]:
        """
        Search for candidate templates using vector similarity
        """
        # Search vector store directly
        settings = get_sql_settings()
        candidates = self.vector_store.search(
            query=query,
            top_k=settings.SQL_SEARCH_TOP_K,
            min_similarity=settings.SQL_MIN_SIMILARITY,
        )

        return candidates

    def _score_template(
        self,
        candidate: Dict[str, Any],
        query: str,
        intent: Optional[str],
        entities: Dict[str, List[str]],
    ) -> Dict[str, Any]:
        """
        Calculate composite score for a template candidate with dimension validation
        """
        # 1. Semantic similarity score (from vector search)
        similarity_score = candidate.get("similarity_score", 0.0)
        weighted_similarity = similarity_score * self.similarity_weight

        # 2. Intent match score - SIMPLIFIED
        # Give full credit if template has an intent tag
        template_intent = candidate.get("intent", "")
        intent_match = 1.0 if template_intent else 0.0

        # DEBUG: Show intent matching
        if template_intent:
            print(
                f"         Intent: Template has intent '{template_intent}' → Full credit (1.0)"
            )
        else:
            print(f"         Intent: No intent in template → No credit (0.0)")

        weighted_intent = intent_match * self.intent_weight

        # 3. Entity coverage score
        required_entities = candidate.get("entities", [])
        entity_score, missing_entities = self._calculate_entity_coverage(
            required_entities, entities
        )
        weighted_entity = entity_score * self.entity_weight

        # DEBUG: Show entity matching
        print(
            f"         Entity coverage: {len(required_entities) - len(missing_entities)}/{len(required_entities)} found = {entity_score}"
        )

        # 4. Missing entity penalty
        penalty = len(missing_entities) * self.missing_entity_penalty

        # 5. DIMENSION VALIDATION (NEW!)
        # Check if query requires dimensions that template doesn't support
        dimension_penalty = self._validate_dimensions(query, entities, candidate)

        if dimension_penalty > 0:
            print(
                f"         ⚠️  Dimension validation: Template missing required dimensions (penalty: {dimension_penalty:.2f})"
            )

        # 6. Final confidence
        final_confidence = (
            weighted_similarity
            + weighted_intent
            + weighted_entity
            - penalty
            - dimension_penalty
        )

        return {
            "similarity_score": similarity_score,
            "intent_score": intent_match,
            "entity_score": entity_score,
            "missing_entities": missing_entities,
            "penalty": penalty,
            "dimension_penalty": dimension_penalty,
            "final_confidence": max(0.0, min(1.0, final_confidence)),
        }

    def _validate_dimensions(
        self, query: str, entities: Dict[str, List[str]], candidate: Dict[str, Any]
    ) -> float:
        """
        Validate if template supports dimensions mentioned in query

        Returns penalty (0.0 = no penalty, 0.3 = 30% penalty for missing dimensions)
        """
        query_lower = query.lower()
        template_sql = candidate.get("sql_template", "").lower()

        penalty = 0.0

        # Check for PBM dimension requirement
        pbm_keywords = [
            "pbm",
            "pharmacy benefit manager",
            "by pbm",
            "grouped by pbm",
            "broken down by pbm",
            "broken out by pbm",
        ]
        query_needs_pbm = any(keyword in query_lower for keyword in pbm_keywords)

        # Also check if ORG entities contain PBM-related terms
        if "ORG" in entities:
            org_entities = entities["ORG"]
            pbm_org_keywords = [
                "pbm",
                "optum",
                "caremark",
                "express scripts",
                "ascent",
                "prime",
                "zinc",
            ]
            if any(
                any(keyword in org.lower() for keyword in pbm_org_keywords)
                for org in org_entities
            ):
                query_needs_pbm = True

        template_has_pbm = "pbm_name" in template_sql

        if query_needs_pbm and not template_has_pbm:
            print(
                f"           🚫 Query needs PBM dimension but template doesn't include pbm_name"
            )
            penalty += 0.3  # 30% penalty - strong signal this template is wrong

        # Check for channel dimension requirement
        channel_keywords = [
            "channel",
            "distribution channel",
            "by channel",
            "grouped by channel",
            "broken down by channel",
            "broken out by channel",
        ]
        query_needs_channel = any(
            keyword in query_lower for keyword in channel_keywords
        )
        template_has_channel = "channel_name" in template_sql

        if query_needs_channel and not template_has_channel:
            print(
                f"           🚫 Query needs channel dimension but template doesn't include channel_name"
            )
            penalty += 0.2  # 20% penalty

        # Check for brand-level granularity requirement
        brand_granularity_keywords = [
            "each brand",
            "every brand",
            "all brands",
            "brand breakdown",
            "by brand",
            "for every brand",
            "per brand",
            "individual brand",
        ]
        query_needs_brands = any(
            keyword in query_lower for keyword in brand_granularity_keywords
        )

        # Check if template groups by brand_name (shows individual brands)
        template_groups_brands = (
            "brand_name" in template_sql and "group by" in template_sql
        )

        # Some templates might aggregate across brands instead of showing individual brands
        if query_needs_brands and not template_groups_brands:
            # Check if template groups by therapeutic_class instead (wrong granularity)
            if "therapeutic_class" in template_sql and "group by" in template_sql:
                print(
                    f"           🚫 Query needs brand-level data but template groups by therapeutic_class"
                )
                penalty += 0.25  # 25% penalty - grouping at wrong level

        return penalty

    def _calculate_entity_coverage(
        self, required_entities: List[str], extracted_entities: Dict[str, List[str]]
    ) -> tuple[float, List[str]]:
        """
        Calculate entity coverage score with smart type mapping
        """
        if not required_entities:
            return 1.0, []

        # Entity type mappings (NER types → Template column names)
        entity_type_map = {
            "brand_name": ["PRODUCT", "brand"],
            "organization": ["ORG", "pbm", "organization"],
            "generic_name": ["PRODUCT", "generic"],
            "channel": ["CHANNEL"],
            "metric": ["METRIC"],
            "therapeutic_class": ["PRODUCT", "therapeutic"],
        }

        # Check which required entities are present
        found = 0
        missing = []

        for required in required_entities:
            required_lower = required.lower()

            # Get valid entity types for this required entity
            valid_types = entity_type_map.get(required_lower, [required_lower])

            # Check if any extracted entities of these types exist
            found_match = False
            for entity_type in valid_types:
                if entity_type.upper() in extracted_entities:
                    if extracted_entities[entity_type.upper()]:
                        found_match = True
                        print(
                            f"           ✓ Found: {required} (matched {entity_type.upper()})"
                        )
                        break

            if found_match:
                found += 1
            else:
                missing.append(required)
                print(f"           ✗ Missing: {required}")

        coverage = found / len(required_entities) if required_entities else 1.0
        return coverage, missing

    def _create_no_match_result(self) -> TemplateMatch:
        """Create result for no template match"""
        return TemplateMatch(
            template_id="",
            confidence=0.0,
            method="llm_fallback",
            similarity_score=0.0,
            intent_score=0.0,
            entity_score=0.0,
            missing_entities=[],
        )

    def _create_low_confidence_match(
        self, template: Dict[str, Any], score: Dict[str, Any]
    ) -> TemplateMatch:
        """Create result for low confidence match (will use LLM fallback)"""
        return TemplateMatch(
            template_id=template["template_id"],
            confidence=score["final_confidence"],
            method="llm_fallback",  # Signal to use LLM instead
            similarity_score=score["similarity_score"],
            intent_score=score["intent_score"],
            entity_score=score["entity_score"],
            missing_entities=score["missing_entities"],
        )
