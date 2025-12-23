#!/usr/bin/env python3
"""
Template Candidate Promotion Tool

Promote approved candidates to production templates.
"""

import sys
import json
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.modules.candidate_store import CandidateStore


def promote_approved_candidates():
    """Promote approved candidates to templates.json"""
    store = CandidateStore()

    # Get approved candidates
    approved = store.get_candidates(status="approved")

    if not approved:
        print("✅ No approved candidates to promote!")
        return

    print(f"\n{'=' * 80}")
    print(f"PROMOTING {len(approved)} APPROVED CANDIDATES")
    print(f"{'=' * 80}\n")

    # Load existing templates
    templates_file = Path("data/templates.json")
    with open(templates_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    templates = data.get("templates", [])
    promoted_count = 0

    for candidate in approved:
        # Generate unique template ID
        template_id = f"trino_llm_{candidate['id']}"

        # Check if already exists
        if any(t["query_id"] == template_id for t in templates):
            print(f"⏭️  Skipping {template_id} (already exists)")
            continue

        # Create template from candidate
        new_template = {
            "query_id": template_id,
            "canonical_prompt": candidate["query"][:100],
            "description": f"LLM-generated: {candidate['natural_language_summary']}",
            "intents": [candidate["intent"]]
            if candidate["intent"] != "unknown"
            else [],
            "required_entities": list(candidate["entities"].keys()),
            "optional_entities": [],
            "sql_template": candidate["generated_sql"],
            "table_dependencies": [
                "transaction_master"
            ],  # Default, should be extracted
            "column_mappings": candidate["entities"],
            "example_prompts": [candidate["query"]],
            "embedding_vector": None,
            "usage_count": 0,
            "success_rate": 1.0,
            "created_at": datetime.now(datetime.timezone.utc).isoformat() + "Z",
            "last_modified": datetime.now(datetime.timezone.utc).isoformat() + "Z",
            "is_active": True,
            "version": 1,
            "parent_id": None,
            "tags": ["llm-generated", "auto-learned"],
            "sqlagent_intents": [candidate["intent"]]
            if candidate["intent"] != "unknown"
            else [],
            "ner_intent": f"Analyze and return {candidate['natural_language_summary']}",
            "ner_context": "Market access and finance teams need this analysis to make data-driven decisions about pricing, rebates, and channel performance.",
        }

        templates.append(new_template)
        promoted_count += 1

        print(f"✅ Promoted: {template_id}")
        print(f"   Query: {candidate['query'][:80]}...")
        print(f"   Reviewed by: {candidate['reviewed_by']}")
        print(f"   Notes: {candidate['review_notes'] or 'None'}\n")

    if promoted_count > 0:
        # Update templates.json
        data["templates"] = templates
        data["updated_at"] = datetime.now(datetime.timezone.utc).isoformat()

        with open(templates_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"\n{'=' * 80}")
        print(f"✅ Successfully promoted {promoted_count} candidates!")
        print(f"📝 Updated: {templates_file}")
        print(f"{'=' * 80}\n")

        print("⚠️  IMPORTANT: Run the following command to rebuild the vector store:")
        print("   python tools/build_vector_store.py\n")
    else:
        print("\n⚠️  No new candidates promoted (all already exist)")


if __name__ == "__main__":
    try:
        promote_approved_candidates()
    except KeyboardInterrupt:
        print("\n\n👋 Promotion interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
