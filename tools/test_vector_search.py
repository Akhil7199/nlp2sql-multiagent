"""Test Vector Store Search"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.core.vector_store import VectorStore

load_dotenv()

def test_search():
    print("=" * 70)
    print("  VECTOR STORE SEARCH TEST")
    print("=" * 70)
    print()
    
    # Initialize vector store
    endpoint = os.getenv('SQL_AZURE_SEARCH_ENDPOINT')
    api_key = os.getenv('SQL_AZURE_SEARCH_KEY')
    index_name = os.getenv('SQL_AZURE_SEARCH_INDEX_NAME')
    
    vs = VectorStore(
        endpoint=endpoint,
        index_name=index_name,
        api_key=api_key
    )
    
    # Test queries
    test_queries = [
        "Show me gross to net waterfall for Humira and CVS",
        "What are the top PBMs by rebate percentage?",
        "Compare brand performance across channels",
        "Show quarterly trends for Express Scripts"
    ]
    
    for query in test_queries:
        print(f"Query: {query}")
        print("-" * 70)
        
        results = vs.search(query, top_k=3, min_similarity=0.5)
        
        if results:
            for i, match in enumerate(results, 1):
                print(f"\n  [{i}] Template: {match['template_id']}")
                print(f"      Score: {match['similarity_score']:.3f}")
                print(f"      Description: {match['description'][:80]}...")
                print(f"      Intent: {match['intent']}")
                print(f"      Entities: {', '.join(match['entities'][:3])}")
        else:
            print("  ❌ No matches found")
        
        print()
        print("=" * 70)
        print()

if __name__ == "__main__":
    test_search()
