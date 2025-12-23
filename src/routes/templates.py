"""
Templates API Routes
Complete CRUD operations for template management
"""

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel


# Initialize router
router = APIRouter(prefix="/api", tags=["templates"])


# Pydantic models
class TemplateCreate(BaseModel):
    """Model for creating a new template"""

    canonical_prompt: str
    description: str
    sqlagent_intents: List[str]
    ner_intent: Optional[str] = None
    ner_context: Optional[str] = None
    required_entities: List[str] = []
    optional_entities: List[str] = []
    sql_template: str
    example_prompts: List[str]
    tags: List[str] = []
    table_dependencies: List[str] = ["transaction_master"]


class TemplateUpdate(BaseModel):
    """Model for updating an existing template"""

    canonical_prompt: Optional[str] = None
    description: Optional[str] = None
    sqlagent_intents: Optional[List[str]] = None
    ner_intent: Optional[str] = None
    ner_context: Optional[str] = None
    required_entities: Optional[List[str]] = None
    optional_entities: Optional[List[str]] = None
    sql_template: Optional[str] = None
    example_prompts: Optional[List[str]] = None
    tags: Optional[List[str]] = None
    is_active: Optional[bool] = None


# Helper functions
def load_templates() -> Dict[str, Any]:
    """Load templates from templates.json"""
    templates_path = Path("data/templates.json")

    if not templates_path.exists():
        return {"templates": [], "updated_at": datetime.utcnow().isoformat() + "Z"}

    with open(templates_path, "r") as f:
        return json.load(f)


def save_templates(data: Dict[str, Any]) -> None:
    """Save templates to templates.json"""
    templates_path = Path("data/templates.json")

    # Update timestamp
    data["updated_at"] = datetime.utcnow().isoformat() + "Z"

    with open(templates_path, "w") as f:
        json.dump(data, f, indent=2)


# API Endpoints
@router.get("/templates")
async def get_templates(
    limit: Optional[int] = None,
    is_active: Optional[bool] = None,
    intent: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Get all templates with optional filtering

    Query Parameters:
    - limit: Maximum number of templates to return
    - is_active: Filter by active status
    - intent: Filter by intent
    """
    try:
        data = load_templates()
        templates = data.get("templates", [])

        # Apply filters
        if is_active is not None:
            templates = [t for t in templates if t.get("is_active", True) == is_active]

        if intent:
            templates = [
                t
                for t in templates
                if intent in t.get("sqlagent_intents", [])
                or intent in t.get("intents", [])
            ]

        # Apply limit
        if limit:
            templates = templates[:limit]

        return {
            "success": True,
            "templates": templates,
            "total": len(templates),
            "updated_at": data.get("updated_at"),
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to load templates: {str(e)}"
        )


@router.get("/templates/{template_id}")
async def get_template(template_id: str) -> Dict[str, Any]:
    """Get a specific template by ID"""
    try:
        data = load_templates()
        templates = data.get("templates", [])

        template = next((t for t in templates if t["query_id"] == template_id), None)

        if not template:
            raise HTTPException(
                status_code=404, detail=f"Template {template_id} not found"
            )

        return {"success": True, "template": template}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to load template: {str(e)}"
        )


@router.post("/templates")
async def create_template(template: TemplateCreate) -> Dict[str, Any]:
    """
    Create a new template

    Returns the created template with generated ID
    """
    try:
        data = load_templates()
        templates = data.get("templates", [])

        # Generate unique ID
        template_id = f"trino_manual_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"

        # Create template object
        new_template = {
            "query_id": template_id,
            "canonical_prompt": template.canonical_prompt,
            "description": template.description,
            "ner_intent": template.ner_intent or template.canonical_prompt[:200],
            "ner_context": template.ner_context or "Manually created template",
            "sqlagent_intents": template.sqlagent_intents,
            "intents": template.sqlagent_intents,
            "required_entities": template.required_entities,
            "optional_entities": template.optional_entities,
            "sql_template": template.sql_template,
            "table_dependencies": template.table_dependencies,
            "column_mappings": {},
            "example_prompts": template.example_prompts,
            "embedding_vector": None,
            "usage_count": 0,
            "success_rate": 1.0,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "last_modified": datetime.utcnow().isoformat() + "Z",
            "is_active": True,
            "version": 1,
            "parent_id": None,
            "tags": template.tags + ["manual"],
        }

        # Add to templates
        templates.append(new_template)
        data["templates"] = templates

        # Save
        save_templates(data)

        print(f"✅ Created template {template_id}")

        return {
            "success": True,
            "message": f"Template {template_id} created successfully",
            "template_id": template_id,
            "template": new_template,
        }

    except Exception as e:
        print(f"❌ Error creating template: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to create template: {str(e)}"
        )


@router.put("/templates/{template_id}")
async def update_template(template_id: str, update: TemplateUpdate) -> Dict[str, Any]:
    """
    Update an existing template

    Only provided fields will be updated
    """
    try:
        data = load_templates()
        templates = data.get("templates", [])

        # Find template
        template_index = next(
            (i for i, t in enumerate(templates) if t["query_id"] == template_id), None
        )

        if template_index is None:
            raise HTTPException(
                status_code=404, detail=f"Template {template_id} not found"
            )

        # Update template
        template = templates[template_index]

        update_dict = update.dict(exclude_unset=True)
        for key, value in update_dict.items():
            if key == "sqlagent_intents":
                template["sqlagent_intents"] = value
                template["intents"] = value
            else:
                template[key] = value

        # Update timestamp
        template["last_modified"] = datetime.utcnow().isoformat() + "Z"

        # Save
        templates[template_index] = template
        data["templates"] = templates
        save_templates(data)

        print(f"✅ Updated template {template_id}")

        return {
            "success": True,
            "message": f"Template {template_id} updated successfully",
            "template": template,
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error updating template: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to update template: {str(e)}"
        )


@router.delete("/templates/{template_id}")
async def delete_template(template_id: str) -> Dict[str, Any]:
    """
    Delete (deactivate) a template

    Sets is_active to False instead of removing from file
    """
    try:
        data = load_templates()
        templates = data.get("templates", [])

        # Find template
        template = next((t for t in templates if t["query_id"] == template_id), None)

        if not template:
            raise HTTPException(
                status_code=404, detail=f"Template {template_id} not found"
            )

        # Deactivate instead of deleting
        template["is_active"] = False
        template["last_modified"] = datetime.utcnow().isoformat() + "Z"

        # Save
        save_templates(data)

        print(f"✅ Deactivated template {template_id}")

        return {
            "success": True,
            "message": f"Template {template_id} deactivated successfully",
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error deleting template: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to delete template: {str(e)}"
        )


@router.post("/rebuild-vector-store")
async def rebuild_vector_store() -> Dict[str, Any]:
    """
    Rebuild the vector store from templates

    Runs the Azure-compatible build_vector_store script
    """
    try:
        print("🔄 Starting vector store rebuild...")

        # Check for Windows-compatible script first (no emoji issues)
        windows_script = Path("tools/build_vector_store.py")

        # Try Azure script
        azure_script = Path("tools/rebuild_vector_store_azure.py")

        # Try original script as last fallback
        original_script = Path("tools/build_vector_store.py")

        script_path = None
        if windows_script.exists():
            script_path = windows_script
            print("   Using Windows-compatible rebuild script (no encoding issues)")
        elif azure_script.exists():
            script_path = azure_script
            print("   Using Azure OpenAI rebuild script")
        elif original_script.exists():
            script_path = original_script
            print("   Using original rebuild script")
        else:
            raise HTTPException(
                status_code=404,
                detail="Vector store rebuild script not found. Please copy build_vector_store_windows.py to tools/ folder.",
            )

        # Run the script using the SAME Python interpreter that's running this app
        # This ensures we use the .venv Python, not system Python
        import sys

        result = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout for Azure API calls
        )

        if result.returncode == 0:
            print("✅ Vector store rebuilt successfully")
            return {
                "success": True,
                "message": "Vector store rebuilt successfully",
                "output": result.stdout,
            }
        else:
            print(f"❌ Vector store rebuild failed: {result.stderr}")
            return {
                "success": False,
                "message": "Vector store rebuild failed",
                "error": result.stderr,
            }

    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=504, detail="Vector store rebuild timed out (>5 minutes)"
        )
    except Exception as e:
        print(f"❌ Error rebuilding vector store: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to rebuild vector store: {str(e)}"
        )


@router.get("/templates/stats/summary")
async def get_template_stats() -> Dict[str, Any]:
    """Get template statistics"""
    try:
        data = load_templates()
        templates = data.get("templates", [])

        active = [t for t in templates if t.get("is_active", True)]
        inactive = [t for t in templates if not t.get("is_active", True)]

        manual = [t for t in active if "manual" in t.get("tags", [])]
        llm_generated = [t for t in active if "llm-generated" in t.get("tags", [])]

        # Get intent distribution
        intent_counts = {}
        for template in active:
            for intent in template.get("sqlagent_intents", []) or template.get(
                "intents", []
            ):
                intent_counts[intent] = intent_counts.get(intent, 0) + 1

        return {
            "success": True,
            "total": len(templates),
            "active": len(active),
            "inactive": len(inactive),
            "manual": len(manual),
            "llm_generated": len(llm_generated),
            "intent_distribution": intent_counts,
            "updated_at": data.get("updated_at"),
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to get template stats: {str(e)}"
        )
