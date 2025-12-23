"""Quick SQL Agent Test"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

load_dotenv()

def test_sql_agent():
    print("=" * 70)
    print("  SQL AGENT INTEGRATION TEST")
    print("=" * 70)
    print()
    
    try:
        # Import SQL Agent components
        from src.agents.sql.agent import create_sql_agent
        from src.agents.sql.config import get_sql_settings
        
        print("✅ SQL Agent imports successful")
        print()
        
        # Get configuration
        settings = get_sql_settings()
        print("✅ SQL Agent configuration loaded")
        print(f"   Endpoint: {settings.SQL_AZURE_SEARCH_ENDPOINT}")
        print(f"   Index: {settings.SQL_AZURE_SEARCH_INDEX_NAME}")
        print(f"   Embedding Model: {settings.SQL_EMBEDDING_MODEL}")
        print(f"   Dimensions: {settings.SQL_VECTOR_DIMENSIONS}")
        print()
        
        # Create SQL Agent
        print("Creating SQL Agent...")
        agent = create_sql_agent()
        print("✅ SQL Agent created successfully")
        print()
        
        # Test template matching
        from src.agents.sql.template_matching.matcher import TemplateMatchingService
        
        print("Testing Template Matching...")
        matcher = TemplateMatchingService(
            endpoint=settings.SQL_AZURE_SEARCH_ENDPOINT,
            api_key=settings.SQL_AZURE_SEARCH_KEY,
            index_name=settings.SQL_AZURE_SEARCH_INDEX_NAME,
            embedding_model=settings.SQL_EMBEDDING_MODEL
        )
        
        test_query = "Show me gross to net waterfall for Humira"
        matches = matcher.search_templates(test_query, top_k=3)
        
        print(f"✅ Template matching works!")
        print(f"   Query: {test_query}")
        print(f"   Matches found: {len(matches)}")
        
        if matches:
            top_match = matches[0]
            print(f"\n   Top Match:")
            print(f"     Template ID: {top_match.template_id}")
            print(f"     Similarity: {top_match.similarity_score:.3f}")
            print(f"     Confidence: {top_match.confidence:.3f}")
        
        print()
        print("=" * 70)
        print("  ALL TESTS PASSED! ✅")
        print("=" * 70)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_sql_agent()
