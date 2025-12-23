"""Verify SQL Agent Configuration"""
import os
from dotenv import load_dotenv

load_dotenv()

print("=" * 70)
print("  SQL AGENT CONFIGURATION CHECK")
print("=" * 70)
print()

config = {
    "Azure Search Endpoint": os.getenv('SQL_AZURE_SEARCH_ENDPOINT'),
    "Azure Search Index": os.getenv('SQL_AZURE_SEARCH_INDEX_NAME'),
    "Embedding Model": os.getenv('SQL_EMBEDDING_MODEL'),
    "Vector Dimensions": os.getenv('SQL_VECTOR_DIMENSIONS'),
    "Search Top K": os.getenv('SQL_SEARCH_TOP_K'),
    "Min Similarity": os.getenv('SQL_MIN_SIMILARITY'),
    "Templates File": os.getenv('SQL_TEMPLATES_FILE'),
    "Trino Host": os.getenv('TRINO_HOST'),
    "Trino Catalog": os.getenv('TRINO_CATALOG'),
    "Trino Schema": os.getenv('TRINO_SCHEMA')
}

for key, value in config.items():
    status = "✅" if value else "❌"
    display_value = value if value and "KEY" not in key.upper() else ("*" * 10 if value else "Missing")
    print(f"{status} {key}: {display_value}")

print()
print("=" * 70)
