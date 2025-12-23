"""Recreate Azure Search Index with NEW schema matching build_vector_store.py"""

import os
from dotenv import load_dotenv
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SimpleField,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    VectorSearch,
    HnswAlgorithmConfiguration,
    VectorSearchProfile,
)
from azure.core.credentials import AzureKeyCredential

load_dotenv()


def create_index():
    endpoint = os.getenv("SQL_AZURE_SEARCH_ENDPOINT")
    api_key = os.getenv("SQL_AZURE_SEARCH_KEY")
    index_name = os.getenv("SQL_AZURE_SEARCH_INDEX_NAME")

    print(f"Recreating index: {index_name}")
    print(f"Endpoint: {endpoint}")
    print()

    # Initialize client
    client = SearchIndexClient(endpoint, AzureKeyCredential(api_key))

    # Delete existing index
    try:
        client.delete_index(index_name)
        print(f"✅ Deleted existing index: {index_name}")
    except:
        print(f"ℹ️  Index {index_name} doesn't exist (will create new)")

    # Define fields matching build_vector_store.py NEW schema
    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SearchableField(name="intent", type=SearchFieldDataType.String),
        SearchableField(name="description", type=SearchFieldDataType.String),
        SimpleField(name="template_sql", type=SearchFieldDataType.String),
        SimpleField(
            name="entities",
            type=SearchFieldDataType.Collection(SearchFieldDataType.String),
            filterable=True,
        ),
        SearchableField(
            name="sample_questions",
            type=SearchFieldDataType.Collection(SearchFieldDataType.String),
        ),
        SimpleField(name="usage_count", type=SearchFieldDataType.Int32),
        SimpleField(name="success_count", type=SearchFieldDataType.Int32),
        SimpleField(name="failure_count", type=SearchFieldDataType.Int32),
        SimpleField(name="avg_confidence", type=SearchFieldDataType.Double),
        SimpleField(name="created_at", type=SearchFieldDataType.DateTimeOffset),
        SimpleField(name="updated_at", type=SearchFieldDataType.DateTimeOffset),
        SimpleField(name="created_by", type=SearchFieldDataType.String),
        SimpleField(name="validation_status", type=SearchFieldDataType.String),
        SearchField(
            name="embedding",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=384,  # sentence-transformers dimension
            vector_search_profile_name="vector-profile",
        ),
    ]

    # Configure vector search
    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="hnsw-config")],
        profiles=[
            VectorSearchProfile(
                name="vector-profile", algorithm_configuration_name="hnsw-config"
            )
        ],
    )

    # Create index
    index = SearchIndex(name=index_name, fields=fields, vector_search=vector_search)

    result = client.create_index(index)
    print(f"✅ Created new index: {result.name}")
    print(f"   Vector dimensions: 384 (sentence-transformers)")
    print(f"   Schema: NEW (matches build_vector_store.py)")
    print()
    print("🎉 Index ready for template indexing!")
    print()
    print("Next steps:")
    print("  1. Run: python tools/build_vector_store.py")
    print("  2. Test templates will match!")


if __name__ == "__main__":
    create_index()
