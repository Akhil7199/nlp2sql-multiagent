import os
from dotenv import load_dotenv
from src.core.vector_store import VectorStore

# Load environment variables
load_dotenv()

# Print config to debug
print("🔍 Configuration Check:")
print(f"  AZURE_SEARCH_ENDPOINT: {os.getenv('AZURE_SEARCH_ENDPOINT')}")
print(f"  AZURE_SEARCH_INDEX_NAME: {os.getenv('AZURE_SEARCH_INDEX_NAME')}")
print(f"  AZURE_SEARCH_KEY: {'***' if os.getenv('AZURE_SEARCH_KEY') else 'NOT SET'}")
print()

# Use the index name from your build output
index_name = os.getenv("AZURE_SEARCH_INDEX_NAME") or "nlp2sql-templates"

print(f"Using index: {index_name}\n")

# Initialize vector store
try:
    vs = VectorStore(
        endpoint=os.getenv(
            "AZURE_SEARCH_ENDPOINT", "https://fundaeai.search.windows.net"
        ),
        index_name=index_name,
        api_key=os.getenv("AZURE_SEARCH_KEY"),
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        dimensions=384,
    )
    print("✅ Vector Store initialized successfully\n")
except Exception as e:
    print(f"❌ Failed to initialize Vector Store: {e}")
    exit(1)

# Test queries
test_queries = [
    "Show me base rebate trends for Rofloxisolo across Zinc, Ascent, OptumRx, and Prime over the last 9 quarters",
    "Compare base rebate percentages for Rofloxisolo by PBM over time",
    "multi PBM rebate trend",
    "quarterly rebate comparison multiple PBMs",
]

print("=" * 80)
print("TEMPLATE SEARCH TEST")
print("=" * 80)

for query in test_queries:
    print(f"\n{'=' * 80}")
    print(f"Query: {query[:70]}...")
    print(f"{'=' * 80}")

    results = vs.search(query, top_k=5, min_similarity=0.5)

    if not results:
        print("  ❌ No results found!")
        continue

    found_our_template = False
    for i, result in enumerate(results, 1):
        template_id = result.get("template_id", "UNKNOWN")
        similarity = result.get("similarity_score", 0.0)
        description = result.get("description", "N/A")

        is_ours = template_id == "trino_multi_pbm_rebate_trend"
        marker = "🎯" if is_ours else "  "

        print(f"\n{marker} {i}. Template: {template_id}")
        print(f"   Similarity: {similarity:.4f}")
        print(f"   Description: {description[:80]}...")

        if is_ours:
            print(f"   ✅ FOUND OUR TEMPLATE AT POSITION {i}!")
            found_our_template = True

    if not found_our_template:
        print(f"\n   ❌ trino_multi_pbm_rebate_trend NOT in top 5")

# Check if template exists anywhere in index
print("\n" + "=" * 80)
print("CHECKING IF TEMPLATE EXISTS IN INDEX (any position):")
print("=" * 80)

results = vs.search("trino_multi_pbm_rebate_trend", top_k=30, min_similarity=0.0)
found = False

for i, r in enumerate(results, 1):
    if r.get("template_id") == "trino_multi_pbm_rebate_trend":
        print(f"✅ Template FOUND at position {i}!")
        print(f"   Similarity to its own ID: {r.get('similarity_score', 0.0):.4f}")
        print(f"   Description: {r.get('description', 'N/A')}")
        print(f"   Example prompts: {r.get('example_prompts', [])[:2]}")
        found = True
        break

if not found:
    print("❌ Template NOT FOUND in index at all!")
    print("   → Vector store rebuild may have failed")
    print("   → Or template is not marked as active")

print("\n" + "=" * 80)
print("DONE")
print("=" * 80)
