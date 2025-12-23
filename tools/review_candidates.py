#!/usr/bin/env python3
"""
Template Candidate Review Tool

Review LLM-generated SQL queries and approve/reject them for promotion to templates.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.modules.candidate_store import CandidateStore


def review_candidates():
    """Interactive candidate review"""
    store = CandidateStore()

    # Get statistics
    stats = store.get_stats()
    print("\n" + "=" * 80)
    print("TEMPLATE CANDIDATE REVIEW")
    print("=" * 80)
    print(f"Pending Review: {stats['pending_review']}")
    print(f"Approved: {stats['approved']}")
    print(f"Rejected: {stats['rejected']}")
    print("=" * 80)

    # Get pending candidates
    pending = store.get_candidates(status="pending_review", limit=50)

    if not pending:
        print("\n✅ No candidates pending review!")
        return

    print(f"\nReviewing {len(pending)} pending candidates...\n")

    for i, candidate in enumerate(pending, 1):
        print(f"\n{'=' * 80}")
        print(f"CANDIDATE {i}/{len(pending)}: {candidate['id']}")
        print(f"{'=' * 80}")
        print(f"\n📝 Original Query:")
        print(f"   {candidate['query']}")

        print(f"\n🎯 Intent:")
        print(f"   {candidate['intent']}")

        print(f"\n🏷️  Entities:")
        for entity_type, values in candidate["entities"].items():
            print(f"   {entity_type}: {values}")

        print(f"\n📊 Execution Metrics:")
        metrics = candidate["execution_metrics"]
        print(f"   Rows: {metrics.get('row_count', 'N/A')}")
        print(f"   Time: {metrics.get('execution_time_ms', 'N/A')}ms")
        print(f"   Columns: {', '.join(metrics.get('columns', []))}")

        print(f"\n💻 Generated SQL:")
        print("-" * 80)
        # Pretty print SQL
        sql = candidate["generated_sql"]
        if len(sql) > 500:
            print(sql[:500] + "...")
            print(f"\n   (SQL truncated - {len(sql)} chars total)")
        else:
            print(sql)
        print("-" * 80)

        print(f"\n⏰ Created: {candidate['created_at']}")

        # Get user action
        print("\n" + "=" * 80)
        action = (
            input("Action? [a]pprove / [r]eject / [s]kip / [v]iew full / [q]uit: ")
            .lower()
            .strip()
        )

        if action == "q":
            print("\n👋 Exiting review...")
            break
        elif action == "v":
            # View full SQL
            print("\n" + "=" * 80)
            print("FULL SQL:")
            print("=" * 80)
            print(sql)
            print("=" * 80)
            action = input("\nAction? [a]pprove / [r]eject / [s]kip: ").lower().strip()

        if action == "a":
            notes = input("Review notes (optional): ").strip()
            reviewer = input("Your name (optional): ").strip() or "admin"

            store.update_status(
                candidate["id"],
                "approved",
                notes=notes if notes else None,
                reviewed_by=reviewer,
            )
            print(f"✅ Approved candidate {candidate['id']}")

        elif action == "r":
            reason = input("Rejection reason: ").strip()
            reviewer = input("Your name (optional): ").strip() or "admin"

            store.update_status(
                candidate["id"], "rejected", notes=reason, reviewed_by=reviewer
            )
            print(f"❌ Rejected candidate {candidate['id']}")

        elif action == "s":
            print(f"⏭️  Skipped candidate {candidate['id']}")
            continue
        else:
            print(f"⚠️  Invalid action, skipping...")

    # Final stats
    final_stats = store.get_stats()
    print("\n" + "=" * 80)
    print("REVIEW COMPLETE")
    print("=" * 80)
    print(f"Pending Review: {final_stats['pending_review']}")
    print(f"Approved: {final_stats['approved']}")
    print(f"Rejected: {final_stats['rejected']}")
    print("=" * 80)


if __name__ == "__main__":
    try:
        review_candidates()
    except KeyboardInterrupt:
        print("\n\n👋 Review interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
