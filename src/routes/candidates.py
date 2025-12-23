"""
Candidates API Routes
Handles review and management of auto-learned SQL template candidates
"""

import json
from pathlib import Path
from fastapi import APIRouter, HTTPException
from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel

from src.modules.candidate_store import CandidateStore

# Initialize router
router = APIRouter(prefix="/api", tags=["candidates"])

# Initialize candidate store
candidate_store = CandidateStore()


# Pydantic models for requests
class CandidateApproval(BaseModel):
    """Request model for approving/reviewing a candidate"""

    action: Optional[str] = "approve"  # "approve" or "reject"
    template_id: Optional[str] = None
    notes: Optional[str] = None


class CandidateRejection(BaseModel):
    """Request model for rejecting a candidate"""

    reason: Optional[str] = None


# Helper function to serialize datetime objects
def serialize_datetime(obj: Any) -> Any:
    """
    Recursively convert datetime objects to ISO format strings
    FastAPI can't automatically serialize datetime objects in nested dicts
    """
    if isinstance(obj, datetime):
        return obj.isoformat()
    elif isinstance(obj, dict):
        return {k: serialize_datetime(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [serialize_datetime(item) for item in obj]
    return obj


@router.get("/candidates")
async def get_candidates(status: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Get list of template candidates

    Query Parameters:
    - status: Filter by status (pending_review, approved, rejected)

    Returns:
    - List of candidate objects
    """
    try:
        candidates = candidate_store.get_candidates(status=status)

        # Serialize datetime objects to ISO strings
        serialized_candidates = serialize_datetime(candidates)

        return serialized_candidates

    except Exception as e:
        print(f"Error in get_candidates: {e}")
        import traceback

        traceback.print_exc()
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve candidates: {str(e)}"
        )


@router.get("/candidates/{candidate_id}")
async def get_candidate(candidate_id: str) -> Dict[str, Any]:
    """
    Get a specific candidate by ID

    Path Parameters:
    - candidate_id: The unique ID of the candidate

    Returns:
    - Candidate object with all details
    """
    try:
        candidate = candidate_store.get_candidate(candidate_id)

        if not candidate:
            raise HTTPException(
                status_code=404, detail=f"Candidate {candidate_id} not found"
            )

        # Serialize datetime objects
        serialized_candidate = serialize_datetime(candidate)

        return serialized_candidate

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in get_candidate: {e}")
        import traceback

        traceback.print_exc()
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve candidate: {str(e)}"
        )


@router.post("/candidates/{candidate_id}/review")
async def review_candidate(
    candidate_id: str, review: CandidateApproval
) -> Dict[str, Any]:
    """
    Review a candidate (approve or reject)

    Path Parameters:
    - candidate_id: The unique ID of the candidate

    Request Body:
    - action: "approve" or "reject"
    - template_id: The ID to assign (for approve)
    - notes: Optional notes

    Returns:
    - Success message with details
    """
    try:
        # Get the candidate
        candidate = candidate_store.get_candidate(candidate_id)

        if not candidate:
            raise HTTPException(
                status_code=404, detail=f"Candidate {candidate_id} not found"
            )

        # Determine action from the request
        action = review.action if hasattr(review, "action") else "approve"

        if action == "approve":
            # Generate template ID
            template_id = f"trino_llm_{candidate_id}"

            # Add to templates.json
            try:
                templates_path = Path("data/templates.json")

                if not templates_path.exists():
                    raise HTTPException(
                        status_code=500, detail="templates.json not found"
                    )

                # Read templates
                with open(templates_path, "r") as f:
                    templates_data = json.load(f)

                # Create new template from candidate
                new_template = {
                    "query_id": template_id,
                    "canonical_prompt": candidate["query"][:200],
                    "description": f"Auto-learned: {candidate['natural_language_summary'][:100]}",
                    "ner_intent": candidate.get("intent", "")[:200],
                    "ner_context": "Auto-learned template from successful LLM-generated query",
                    "sqlagent_intents": [candidate.get("intent", "aggregation")],
                    "intents": [candidate.get("intent", "aggregation")],
                    "required_entities": list(candidate.get("entities", {}).keys()),
                    "optional_entities": [],
                    "sql_template": candidate["generated_sql"],
                    "table_dependencies": ["transaction_master"],
                    "column_mappings": candidate.get("entities", {}),
                    "example_prompts": [candidate["query"]],
                    "embedding_vector": None,
                    "usage_count": 0,
                    "success_rate": 1.0,
                    "created_at": datetime.utcnow().isoformat() + "Z",
                    "last_modified": datetime.utcnow().isoformat() + "Z",
                    "is_active": True,
                    "version": 1,
                    "parent_id": None,
                    "tags": ["llm-generated", "auto-learned", "approved"],
                }

                # Add to templates list
                templates_data["templates"].append(new_template)
                templates_data["updated_at"] = datetime.utcnow().isoformat() + "Z"

                # Save templates.json
                with open(templates_path, "w") as f:
                    json.dump(templates_data, f, indent=2)

                print(f"✅ Added template {template_id} to templates.json")

            except Exception as e:
                print(f"❌ Error adding template: {e}")
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to add template to templates.json: {str(e)}",
                )

            # Update candidate status
            candidate_store.update_status(
                candidate_id=candidate_id, status="approved", notes=review.notes
            )

            return {
                "success": True,
                "status": "success",
                "message": f"Template {template_id} added successfully!",
                "template_id": template_id,
                "candidate_id": candidate_id,
                "action": "approved",
            }
        else:  # reject
            candidate_store.update_status(
                candidate_id=candidate_id, status="rejected", notes=review.notes
            )

            return {
                "success": True,
                "status": "success",
                "message": f"Candidate {candidate_id} rejected",
                "candidate_id": candidate_id,
                "action": "rejected",
            }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in review_candidate: {e}")
        import traceback

        traceback.print_exc()
        raise HTTPException(
            status_code=500, detail=f"Failed to review candidate: {str(e)}"
        )


@router.post("/candidates/{candidate_id}/approve")
async def approve_candidate(
    candidate_id: str, approval: CandidateApproval
) -> Dict[str, Any]:
    """
    Approve a candidate and promote it to a template

    Path Parameters:
    - candidate_id: The unique ID of the candidate

    Request Body:
    - template_id: Optional ID to assign to the new template
    - notes: Optional approval notes

    Returns:
    - Success message with template ID
    """
    try:
        # Get the candidate
        candidate = candidate_store.get_candidate(candidate_id)

        if not candidate:
            raise HTTPException(
                status_code=404, detail=f"Candidate {candidate_id} not found"
            )

        # Generate template ID if not provided
        template_id = approval.template_id or f"trino_llm_{candidate_id}"

        # Update status
        candidate_store.update_status(
            candidate_id=candidate_id, status="approved", notes=approval.notes
        )

        return {
            "status": "success",
            "message": f"Candidate {candidate_id} approved",
            "template_id": template_id,
            "candidate_id": candidate_id,
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in approve_candidate: {e}")
        import traceback

        traceback.print_exc()
        raise HTTPException(
            status_code=500, detail=f"Failed to approve candidate: {str(e)}"
        )


@router.post("/candidates/{candidate_id}/reject")
async def reject_candidate(
    candidate_id: str, rejection: CandidateRejection
) -> Dict[str, Any]:
    """
    Reject a candidate

    Path Parameters:
    - candidate_id: The unique ID of the candidate

    Request Body:
    - reason: Optional rejection reason

    Returns:
    - Success message
    """
    try:
        # Get the candidate
        candidate = candidate_store.get_candidate(candidate_id)

        if not candidate:
            raise HTTPException(
                status_code=404, detail=f"Candidate {candidate_id} not found"
            )

        # Update status
        candidate_store.update_status(
            candidate_id=candidate_id, status="rejected", notes=rejection.reason
        )

        return {
            "status": "success",
            "message": f"Candidate {candidate_id} rejected",
            "candidate_id": candidate_id,
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in reject_candidate: {e}")
        import traceback

        traceback.print_exc()
        raise HTTPException(
            status_code=500, detail=f"Failed to reject candidate: {str(e)}"
        )


@router.delete("/candidates/{candidate_id}")
async def delete_candidate(candidate_id: str) -> Dict[str, Any]:
    """
    Delete a candidate

    Path Parameters:
    - candidate_id: The unique ID of the candidate

    Returns:
    - Success message
    """
    try:
        # Get the candidate first to verify it exists
        candidate = candidate_store.get_candidate(candidate_id)

        if not candidate:
            raise HTTPException(
                status_code=404, detail=f"Candidate {candidate_id} not found"
            )

        # Delete the candidate
        # Note: You may need to implement delete_candidate in CandidateStore
        # For now, we can just mark it as deleted
        candidate_store.update_status(
            candidate_id=candidate_id, status="deleted", notes=None
        )

        return {
            "status": "success",
            "message": f"Candidate {candidate_id} deleted",
            "candidate_id": candidate_id,
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in delete_candidate: {e}")
        import traceback

        traceback.print_exc()
        raise HTTPException(
            status_code=500, detail=f"Failed to delete candidate: {str(e)}"
        )


@router.get("/candidates/stats/summary")
async def get_candidates_stats() -> Dict[str, Any]:
    """
    Get summary statistics for candidates

    Returns:
    - Statistics including counts by status
    """
    try:
        all_candidates = candidate_store.list_candidates()

        stats = {
            "total": len(all_candidates),
            "pending_review": len(
                [c for c in all_candidates if c.get("status") == "pending_review"]
            ),
            "approved": len(
                [c for c in all_candidates if c.get("status") == "approved"]
            ),
            "rejected": len(
                [c for c in all_candidates if c.get("status") == "rejected"]
            ),
        }

        return stats

    except Exception as e:
        print(f"Error in get_candidates_stats: {e}")
        import traceback

        traceback.print_exc()
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve statistics: {str(e)}"
        )
