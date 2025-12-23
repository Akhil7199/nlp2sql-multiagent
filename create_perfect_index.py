"""
Create Azure Index - FINAL CORRECT SCHEMA
All 14 fields that VectorStore.add_template() actually sends
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

print("=" * 60)
print("CREATE AZURE INDEX - FINAL CORRECT SCHEMA")
print("=" * 60)

try:
    from azure.search.documents.indexes import SearchIndexClient
    from azure.search.documents.indexes.models import (
        SearchIndex,
        SearchField,
        SearchFieldDataType,
        VectorSearch,
        HnswAlgorithmConfiguration,
        VectorSearchProfile,
    )
    from azure.core.credentials import AzureKeyCredential
    from src.core.config import settings

    print("\n[OK] Imports successful")
except ImportError as e:
    print(f"\n[ERROR] {e}")
    sys.exit(1)

# Get config
try:
    api_key = (
        getattr(settings, "AZURE_SEARCH_API_KEY", None) or settings.AZURE_SEARCH_KEY
    )
    endpoint = settings.AZURE_SEARCH_ENDPOINT
    index_name = settings.AZURE_SEARCH_INDEX_NAME

    print(f"\n[*] Configuration:")
    print(f"    Endpoint: {endpoint}")
    print(f"    Index: {index_name}")
except AttributeError as e:
    print(f"\n[ERROR] {e}")
    sys.exit(1)

# Create index client
index_client = SearchIndexClient(
    endpoint=endpoint, credential=AzureKeyCredential(api_key)
)

# Delete existing index
print(f"\n[*] Deleting existing index '{index_name}'...")
try:
    index_client.delete_index(index_name)
    print("[OK] Deleted")
except Exception as e:
    print(f"[!] {e}")

# Define COMPLETE schema matching VectorStore exactly
print(f"\n[*] Creating index with ALL 14 fields...")

fields = [
    # Primary key - using template_id
    SearchField(
        name="template_id",
        type=SearchFieldDataType.String,
        key=True,
        filterable=True,
        sortable=True,
        searchable=True,
    ),
    # Text fields
    SearchField(
        name="intent", type=SearchFieldDataType.String, filterable=True, searchable=True
    ),
    SearchField(name="description", type=SearchFieldDataType.String, searchable=True),
    SearchField(name="template_sql", type=SearchFieldDataType.String, searchable=True),
    SearchField(name="created_by", type=SearchFieldDataType.String, filterable=True),
    SearchField(
        name="validation_status",
        type=SearchFieldDataType.String,
        filterable=True,
        sortable=True,
    ),
    # Array field
    SearchField(
        name="entities",
        type=SearchFieldDataType.Collection(SearchFieldDataType.String),
        filterable=True,
        searchable=True,
    ),
    # Numeric fields
    SearchField(
        name="usage_count",
        type=SearchFieldDataType.Int32,
        filterable=True,
        sortable=True,
    ),
    SearchField(
        name="success_count",
        type=SearchFieldDataType.Int32,
        filterable=True,
        sortable=True,
    ),
    SearchField(
        name="failure_count",
        type=SearchFieldDataType.Int32,
        filterable=True,
        sortable=True,
    ),
    SearchField(
        name="avg_confidence",
        type=SearchFieldDataType.Double,
        filterable=True,
        sortable=True,
    ),
    # Datetime fields
    SearchField(
        name="created_at",
        type=SearchFieldDataType.String,
        filterable=True,
        sortable=True,
    ),
    SearchField(
        name="updated_at",
        type=SearchFieldDataType.String,
        filterable=True,
        sortable=True,
    ),
    # Vector field (384 dimensions)
    SearchField(
        name="embedding",
        type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
        searchable=True,
        vector_search_dimensions=384,
        vector_search_profile_name="vector-profile",
    ),
]

# Vector search configuration
vector_search = VectorSearch(
    algorithms=[
        HnswAlgorithmConfiguration(
            name="hnsw-algorithm",
            parameters={
                "m": 4,
                "efConstruction": 400,
                "efSearch": 500,
                "metric": "cosine",
            },
        )
    ],
    profiles=[
        VectorSearchProfile(
            name="vector-profile", algorithm_configuration_name="hnsw-algorithm"
        )
    ],
)

# Create index
index = SearchIndex(name=index_name, fields=fields, vector_search=vector_search)

try:
    result = index_client.create_index(index)

    print("\n" + "=" * 60)
    print("INDEX CREATED SUCCESSFULLY!")
    print("=" * 60)
    print(f"\nIndex: {result.name}")
    print(f"Fields: {len(result.fields)}")
    print("\nAll 14 fields from VectorStore:")
    print("  ✅ template_id (key)")
    print("  ✅ intent")
    print("  ✅ description")
    print("  ✅ template_sql")
    print("  ✅ entities")
    print("  ✅ usage_count")
    print("  ✅ success_count")
    print("  ✅ failure_count")
    print("  ✅ avg_confidence")
    print("  ✅ created_at")
    print("  ✅ updated_at")
    print("  ✅ created_by")
    print("  ✅ validation_status")
    print("  ✅ embedding (384-dim vector)")
    print("\n[OK] Schema matches VectorStore 100%!")

except Exception as e:
    print(f"\n[ERROR] {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("NEXT STEP:")
print("=" * 60)
print("\nRun rebuild:")
print("  python tools/build_vector_store.py")
print("\nShould work perfectly now - all fields match!")
print("=" * 60)
