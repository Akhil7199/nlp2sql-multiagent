"""Check Azure Search Index Schema"""
import os
from dotenv import load_dotenv
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.core.credentials import AzureKeyCredential
import json

load_dotenv()

endpoint = os.getenv('SQL_AZURE_SEARCH_ENDPOINT')
api_key = os.getenv('SQL_AZURE_SEARCH_KEY')
index_name = os.getenv('SQL_AZURE_SEARCH_INDEX_NAME')

print(f"Checking index: {index_name}")
print(f"Endpoint: {endpoint}")
print()

# Get index definition
index_client = SearchIndexClient(endpoint, AzureKeyCredential(api_key))
index = index_client.get_index(index_name)

print("=" * 70)
print("INDEX SCHEMA")
print("=" * 70)
print(f"Index Name: {index.name}")
print(f"Fields:")
for field in index.fields:
    print(f"  - {field.name} ({field.type}) - Key: {field.key}, Searchable: {field.searchable}")
print()
print("=" * 70)
