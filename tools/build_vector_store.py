"""
Vector Store Rebuild - Azure Cognitive Search
Correct implementation using add_template() method
Windows Compatible (no emoji characters)
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

print("Vector Store Rebuild - Azure Cognitive Search")
print("=" * 60)

try:
    from src.core.vector_store import VectorStore
    from src.core.config import settings
except ImportError as e:
    print(f"ERROR: Could not import required modules: {e}")
    sys.exit(1)


def load_templates() -> List[Dict[str, Any]]:
    """Load templates from templates.json"""
    templates_path = Path("data/templates.json")

    if not templates_path.exists():
        raise FileNotFoundError(f"Templates file not found: {templates_path}")

    with open(templates_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data.get("templates", [])


def main():
    """Main rebuild process"""
    try:
        print("\n[*] Initializing Vector Store with Azure config...")

        # Get Azure config from settings
        # Try both possible variable names for API key
        api_key = None
        try:
            api_key = settings.AZURE_SEARCH_API_KEY
        except AttributeError:
            api_key = settings.AZURE_SEARCH_KEY
            print("    Using AZURE_SEARCH_KEY from .env")

        endpoint = settings.AZURE_SEARCH_ENDPOINT
        index_name = settings.AZURE_SEARCH_INDEX_NAME

        print(f"    Endpoint: {endpoint}")
        print(f"    Index: {index_name}")

        # Initialize vector store
        vector_store = VectorStore(
            endpoint=endpoint, index_name=index_name, api_key=api_key
        )

        print(f"    Dimensions: {vector_store.dimensions}")

        # Load templates
        print("\n[*] Loading templates...")
        templates = load_templates()
        print(f"    Found {len(templates)} total templates")

        # Filter active templates
        active_templates = [t for t in templates if t.get("is_active", True)]
        print(f"    Active templates: {len(active_templates)}")

        if not active_templates:
            print("\n[!] No active templates to process")
            return

        # Add templates one by one
        print("\n[*] Adding templates to Azure index...")
        success_count = 0
        error_count = 0

        for i, template in enumerate(active_templates, 1):
            template_id = template.get("query_id", f"template_{i}")

            try:
                # Progress indicator
                print(
                    f"    [{i}/{len(active_templates)}] Adding {template_id}...", end=""
                )

                # Add template to index
                vector_store.add_template(template)

                print(" OK")
                success_count += 1

            except Exception as e:
                print(f" ERROR: {e}")
                error_count += 1

        # Summary
        print("\n" + "=" * 60)
        print("REBUILD COMPLETE!")
        print("=" * 60)
        print(f"Total templates: {len(templates)}")
        print(f"Active templates: {len(active_templates)}")
        print(f"Successfully added: {success_count}")
        if error_count > 0:
            print(f"Errors: {error_count}")
        print(f"Azure index: {index_name}")
        print(f"Status: Ready for query matching")
        print("=" * 60)

    except AttributeError as e:
        print(f"\n[ERROR] Missing Azure configuration: {e}")
        print("\nMake sure these are set in your .env file:")
        print("  AZURE_SEARCH_ENDPOINT=https://your-search.search.windows.net")
        print("  AZURE_SEARCH_INDEX_NAME=your-index-name")
        print("  AZURE_SEARCH_API_KEY=your-api-key")
        print("  (or AZURE_SEARCH_KEY=your-api-key)")
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"\n[ERROR] File not found: {e}")
        print("\nMake sure you're in the project root directory.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Rebuild failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[!] Rebuild cancelled by user")
        sys.exit(1)
