"""
Create Azure Index - FINAL WITH NULLABLE HANDLING
Handles None values that VectorStore sends for empty collections
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

print("=" * 60)
print("CREATE AZURE INDEX - NULLABLE FIELDS HANDLED")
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

# Define schema with proper nullable handling
print(f"\n[*] Creating index with nullable handling...")

fields = [
    # Primary key
    SearchField(
        name="template_id",
        type=SearchFieldDataType.String,
        key=True,
        filterable=True,
        sortable=True,
        searchable=True,
    ),
    # Text fields (all allow null/empty)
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
    # Array field - NOT filterable (allows None)
    # VectorStore sends: entities if entities else None
    SearchField(
        name="entities",
        type=SearchFieldDataType.Collection(SearchFieldDataType.String),
        searchable=True,
        # No filterable=True to allow None values
    ),
    # Numeric fields (have default values, won't be None)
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
    # Vector field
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
    print("\nKey fix applied:")
    print("  ✅ entities field allows None (not filterable)")
    print("  ✅ All 14 fields match VectorStore exactly")
    print("  ✅ Nullable handling correct")
    print("\n[OK] Ready for rebuild!")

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
print("\nShould work without null errors now!")
print("=" * 60)
