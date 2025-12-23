"""
Verify Templates in Azure Index
Checks if templates were successfully added to Azure Cognitive Search
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

print("=" * 60)
print("VERIFY AZURE INDEX")
print("=" * 60)

try:
    from src.core.vector_store import VectorStore
    from src.core.config import settings
except ImportError as e:
    print(f"ERROR: {e}")
    sys.exit(1)

# Initialize VectorStore
try:
    api_key = (
        getattr(settings, "AZURE_SEARCH_API_KEY", None) or settings.AZURE_SEARCH_KEY
    )
    vector_store = VectorStore(
        endpoint=settings.AZURE_SEARCH_ENDPOINT,
        index_name=settings.AZURE_SEARCH_INDEX_NAME,
        api_key=api_key,
    )
    print("\n[OK] VectorStore initialized")
    print(f"    Endpoint: {settings.AZURE_SEARCH_ENDPOINT}")
    print(f"    Index: {settings.AZURE_SEARCH_INDEX_NAME}")
except Exception as e:
    print(f"\n[ERROR] Could not initialize: {e}")
    sys.exit(1)

# List templates in index
print("\n" + "=" * 60)
print("TEMPLATES IN AZURE INDEX:")
print("=" * 60)

try:
    templates = vector_store.list_templates(top=100)

    if templates:
        print(f"\nFound {len(templates)} templates:")
        for i, template in enumerate(templates, 1):
            template_id = template.get("template_id", "unknown")
            description = template.get("description", "No description")
            intent = template.get("intent", "No intent")

            print(f"\n  {i}. {template_id}")
            print(f"     Intent: {intent}")
            print(f"     Description: {description[:80]}...")

        print("\n" + "=" * 60)
        print(f"✅ SUCCESS: {len(templates)} templates in Azure!")
        print("=" * 60)
    else:
        print("\n[!] No templates found in index")
        print("\nPossible reasons:")
        print("  - Index is empty")
        print("  - Rebuild failed")
        print("  - Wrong index name")

except Exception as e:
    print(f"\n[ERROR] Could not list templates: {e}")
    import traceback

    traceback.print_exc()

# Test search functionality
print("\n" + "=" * 60)
print("TEST VECTOR SEARCH:")
print("=" * 60)

try:
    print("\n[*] Testing search with sample query...")
    test_query = "gross to net analysis for a product"

    results = vector_store.search(test_query, top_k=3, min_similarity=0.0)

    if results:
        print(f"\n✅ Search works! Found {len(results)} results:")
        for i, result in enumerate(results, 1):
            print(f"\n  {i}. {result.get('template_id')}")
            print(f"     Similarity: {result.get('similarity_score', 0):.2%}")
            print(f"     Intent: {result.get('intent', 'N/A')}")
    else:
        print("\n[!] No search results (but search function works)")

except Exception as e:
    print(f"\n[ERROR] Search failed: {e}")
    import traceback

    traceback.print_exc()

print("\n" + "=" * 60)
print("VERIFICATION COMPLETE")
print("=" * 60)
