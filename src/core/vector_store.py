"""
Vector Store Module for Template Embeddings
Uses Azure AI Search with sentence-transformers (384 dimensions)
Matches nlp2sqlv2.0 configuration
"""

import logging
import json
from typing import List, Dict, Any, Optional
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from azure.core.credentials import AzureKeyCredential
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Vector store for SQL template embeddings using Azure AI Search.
    Uses sentence-transformers locally (all-MiniLM-L6-v2, 384 dimensions).

    Index Schema (NEW):
        - template_id (key)  ← FIXED: was "id"
        - intent (string)
        - description (string)
        - template_sql (string)
        - entities (Collection of strings)
        - sample_questions (Collection of strings)
        - usage_count (int)
        - success_count (int)
        - failure_count (int)
        - avg_confidence (double)
        - created_at (datetime)
        - updated_at (datetime)
        - created_by (string)
        - validation_status (string)
        - embedding (vector, 384-dim)
    """

    def __init__(
        self,
        endpoint: str,
        index_name: str,
        api_key: str,
        embedding_model: str = "all-MiniLM-L6-v2",
        dimensions: int = 384,
    ):
        """Initialize vector store with Azure AI Search and sentence-transformers."""
        self.endpoint = endpoint
        self.index_name = index_name
        self.dimensions = dimensions

        # Initialize Azure Search client
        self.search_client = SearchClient(
            endpoint=endpoint,
            index_name=index_name,
            credential=AzureKeyCredential(api_key),
        )

        # Initialize sentence-transformers model (runs locally)
        logger.info(f"Loading embedding model: {embedding_model}...")
        self.embedding_model = SentenceTransformer(embedding_model)
        logger.info(
            f"Model loaded. Dimension: {self.embedding_model.get_sentence_embedding_dimension()}"
        )

    def embed_text(self, text: str) -> List[float]:
        """Generate embedding vector using sentence-transformers."""
        embedding = self.embedding_model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: float = 0.0,
        filters: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search for similar templates using vector similarity.
        """
        try:
            # DEBUG
            print(f"\n🔍 SEARCH DEBUG:")
            print(f"   Query: '{query[:100]}'")
            print(f"   Top K: {top_k}")
            print(f"   Min similarity: {min_similarity}")

            # Generate query embedding
            query_vector = self.embed_text(query)
            print(f"   Embedding dimension: {len(query_vector)}")

            # Create vectorized query
            vector_query = VectorizedQuery(
                vector=query_vector, k_nearest_neighbors=top_k, fields="embedding"
            )

            # Execute search
            results = self.search_client.search(
                search_text=None,
                vector_queries=[vector_query],
                filter=filters,
                select=[
                    "template_id",
                    "intent",
                    "description",
                    "template_sql",
                    "entities",
                ],  # FIXED: was "id"
                top=top_k,
            )

            # Process results
            matches = []
            result_count = 0
            for result in results:
                result_count += 1
                score = result.get("@search.score", 0.0)
                similarity = min(score, 1.0)

                # DEBUG: Print every result regardless of threshold
                print(
                    f"   Result {result_count}: {result.get('template_id')} - Score: {similarity:.4f} (threshold: {min_similarity})"
                )

                if similarity >= min_similarity:
                    # Read fields directly (no JSON parsing needed)
                    matches.append(
                        {
                            "template_id": result.get(
                                "template_id"
                            ),  # FIXED: was result.get("id")
                            "template_name": result.get(
                                "template_id"
                            ),  # FIXED: was result.get("id")
                            "description": result.get("description", ""),
                            "sql_template": result.get("template_sql", ""),
                            "intent": result.get("intent", ""),  # Direct field
                            "entities": result.get("entities", []),  # Direct array
                            "similarity_score": similarity,
                            "metadata": {},
                        }
                    )

            print(f"   Total results from Azure: {result_count}")
            print(f"   Results above threshold ({min_similarity}): {len(matches)}")

            logger.info(
                f"Found {len(matches)} templates (min_similarity={min_similarity})"
            )
            return matches

        except Exception as e:
            logger.error(f"Vector search failed: {e}", exc_info=True)
            return []

    def add_template(self, template: Dict[str, Any]) -> bool:
        """
        Add or update a template in the vector store.
        Uses RICH embeddings from multiple fields for better matching.
        """
        try:
            # Generate RICH embedding text (like NLP2SQL v2.0)
            embedding_parts = []

            # 1. Description (always present)
            description = template.get("description", "")
            if description:
                embedding_parts.append(description)

            # 2. NER Intent (business intent - NEW field)
            ner_intent = template.get("ner_intent", "")
            if ner_intent:
                embedding_parts.append(ner_intent)

            # 3. NER Context (business context - NEW field)
            ner_context = template.get("ner_context", "")
            if ner_context:
                embedding_parts.append(ner_context)

            # 4. First 3 example prompts (for better matching)
            example_prompts = template.get("example_prompts", [])
            if example_prompts:
                embedding_parts.extend(example_prompts[:3])

            # Combine all parts into rich embedding text
            embedding_text = " ".join(embedding_parts)
            embedding = self.embed_text(embedding_text)

            print(f"\n🔍 RICH EMBEDDING for {template.get('template_id')}:")
            print(f"  Parts used: {len(embedding_parts)}")
            print(f"  - Description: {bool(description)}")
            print(f"  - NER Intent: {bool(ner_intent)}")
            print(f"  - NER Context: {bool(ner_context)}")
            print(
                f"  - Example prompts: {len(example_prompts[:3]) if example_prompts else 0}"
            )
            print(f"  Total text length: {len(embedding_text)} chars")

            # Get datetime values
            from datetime import datetime, timezone

            now_utc = datetime.now(timezone.utc)

            # Extract and clean intent - ENSURE IT'S A STRING!
            intent = template.get("intent", "general_query")
            if isinstance(intent, list):
                intent = ", ".join(str(i) for i in intent)
            elif not isinstance(intent, str):
                intent = str(intent)

            # Extract and clean entities - ENSURE IT'S A LIST OF STRINGS!
            entities = template.get("entities", [])
            if not isinstance(entities, list):
                entities = []
            else:
                entities = [str(e) for e in entities]  # Convert all to strings

            # Extract metadata
            metadata = template.get("metadata", {})

            # Prepare document matching NEW schema (from recreate_index.py)
            document = {
                "template_id": template["query_id"],  # FIXED: was "id"
                "intent": intent,  # Guaranteed string
                "description": description,
                "template_sql": template.get("sql_template", ""),
                "entities": entities
                if entities
                else [],  # ✅ FIXED: Empty array instead of None
                "usage_count": 0,
                "success_count": 0,
                "failure_count": 0,
                "avg_confidence": 1.0,
                "created_at": now_utc.isoformat(),
                "updated_at": now_utc.isoformat(),
                "created_by": "system",
                "validation_status": "validated"
                if metadata.get("is_active", True)
                else "inactive",
                "embedding": embedding,
            }

            # Upload document
            result = self.search_client.upload_documents(documents=[document])

            if result[0].succeeded:
                logger.info(f"Template {template['query_id']} added")
                return True
            else:
                logger.error(f"Failed to add template: {result[0].error_message}")
                return False

        except Exception as e:
            logger.error(f"Error adding template: {e}", exc_info=True)
            return False

    def delete_template(self, template_id: str) -> bool:
        """Delete a template from the vector store."""
        try:
            self.search_client.delete_documents(
                documents=[{"template_id": template_id}]
            )  # FIXED: was "id"
            logger.info(f"Template {template_id} deleted")
            return True
        except Exception as e:
            logger.error(f"Error deleting template: {e}")
            return False

    def get_template(self, template_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a specific template by ID."""
        try:
            result = self.search_client.get_document(key=template_id)
            if result:
                return {
                    "template_id": result.get(
                        "template_id"
                    ),  # FIXED: was result.get("id")
                    "description": result.get("description", ""),
                    "sql_template": result.get("template_sql", ""),
                    "intent": result.get("intent", ""),
                    "entities": result.get("entities", []),
                }
            return None
        except Exception as e:
            logger.error(f"Error retrieving template: {e}")
            return None

    def list_templates(self, top: int = 100) -> List[Dict[str, Any]]:
        """List all templates in the store."""
        try:
            results = self.search_client.search(search_text="*", top=top)
            templates = []
            for result in results:
                templates.append(
                    {
                        "template_id": result.get(
                            "template_id"
                        ),  # FIXED: was result.get("id")
                        "description": result.get("description", ""),
                        "sql_template": result.get("template_sql", ""),
                        "intent": result.get("intent", ""),
                        "entities": result.get("entities", []),
                    }
                )
            return templates
        except Exception as e:
            logger.error(f"Error listing templates: {e}")
            return []
