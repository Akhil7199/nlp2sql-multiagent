"""
Template Candidate Store - SQLite Database

Manages template candidates that are pending human review.
Candidates are LLM-generated SQL queries that performed successfully.
"""

import sqlite3
import json
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional
from pathlib import Path


class CandidateStore:
    """SQLite-based storage for template candidates"""

    def __init__(self, db_path: str = "data/candidates.db"):
        """Initialize candidate store"""
        self.db_path = db_path

        # Ensure data directory exists
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        # Initialize database
        self._init_db()

    def _init_db(self):
        """Create database tables if they don't exist"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS candidates (
                id TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                generated_sql TEXT NOT NULL,
                intent TEXT NOT NULL,
                entities TEXT NOT NULL,
                execution_metrics TEXT NOT NULL,
                natural_language_summary TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending_review',
                review_notes TEXT,
                created_at TEXT NOT NULL,
                reviewed_at TEXT,
                reviewed_by TEXT
            )
        """
        )

        # Create index on status for faster queries
        cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_status 
            ON candidates(status)
        """
        )

        conn.commit()
        conn.close()

    def add_candidate(
        self,
        query: str,
        generated_sql: str,
        intent: str,
        entities: Dict[str, str],
        execution_metrics: Dict[str, Any],
        natural_language_summary: str,
    ) -> str:
        """
        Add a new template candidate

        Args:
            query: Original user query
            generated_sql: LLM-generated SQL
            intent: Query intent
            entities: Extracted entities
            execution_metrics: Query performance metrics
            natural_language_summary: NL response summary

        Returns:
            Candidate ID
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Generate unique ID
        candidate_id = str(uuid.uuid4())[:8]

        # Insert candidate
        cursor.execute(
            """
            INSERT INTO candidates (
                id, query, generated_sql, intent, entities,
                execution_metrics, natural_language_summary,
                status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                candidate_id,
                query,
                generated_sql,
                intent,
                json.dumps(entities),
                json.dumps(execution_metrics),
                natural_language_summary,
                "pending_review",
                datetime.utcnow().isoformat(),
            ),
        )

        conn.commit()
        conn.close()

        return candidate_id

    def get_candidate(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific candidate by ID

        Args:
            candidate_id: Candidate ID

        Returns:
            Candidate dict or None if not found
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT * FROM candidates WHERE id = ?
        """,
            (candidate_id,),
        )

        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        return {
            "id": row["id"],
            "query": row["query"],
            "generated_sql": row["generated_sql"],
            "intent": row["intent"],
            "entities": json.loads(row["entities"]),
            "execution_metrics": json.loads(row["execution_metrics"]),
            "natural_language_summary": row["natural_language_summary"],
            "status": row["status"],
            "review_notes": row["review_notes"],
            "created_at": row["created_at"],
            "reviewed_at": row["reviewed_at"],
            "reviewed_by": row["reviewed_by"],
        }

    def get_candidates(
        self, status: Optional[str] = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Get all candidates, optionally filtered by status

        Args:
            status: Filter by status (pending_review, approved, rejected)
            limit: Maximum number of candidates to return

        Returns:
            List of candidate dicts
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        if status:
            cursor.execute(
                """
                SELECT * FROM candidates 
                WHERE status = ?
                ORDER BY created_at DESC
                LIMIT ?
            """,
                (status, limit),
            )
        else:
            cursor.execute(
                """
                SELECT * FROM candidates 
                ORDER BY created_at DESC
                LIMIT ?
            """,
                (limit,),
            )

        rows = cursor.fetchall()
        conn.close()

        return [
            {
                "id": row["id"],
                "query": row["query"],
                "generated_sql": row["generated_sql"],
                "intent": row["intent"],
                "entities": json.loads(row["entities"]),
                "execution_metrics": json.loads(row["execution_metrics"]),
                "natural_language_summary": row["natural_language_summary"],
                "status": row["status"],
                "review_notes": row["review_notes"],
                "created_at": row["created_at"],
                "reviewed_at": row["reviewed_at"],
                "reviewed_by": row["reviewed_by"],
            }
            for row in rows
        ]

    def update_status(
        self,
        candidate_id: str,
        status: str,
        notes: Optional[str] = None,
        reviewed_by: Optional[str] = None,
    ) -> bool:
        """
        Update candidate status

        Args:
            candidate_id: Candidate ID
            status: New status (approved, rejected)
            notes: Optional review notes
            reviewed_by: Optional reviewer identifier

        Returns:
            True if updated successfully
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            UPDATE candidates
            SET status = ?,
                review_notes = ?,
                reviewed_at = ?,
                reviewed_by = ?
            WHERE id = ?
        """,
            (status, notes, datetime.utcnow().isoformat(), reviewed_by, candidate_id),
        )

        updated = cursor.rowcount > 0
        conn.commit()
        conn.close()

        return updated

    def delete_candidate(self, candidate_id: str) -> bool:
        """
        Delete a candidate

        Args:
            candidate_id: Candidate ID

        Returns:
            True if deleted successfully
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("DELETE FROM candidates WHERE id = ?", (candidate_id,))

        deleted = cursor.rowcount > 0
        conn.commit()
        conn.close()

        return deleted

    def get_stats(self) -> Dict[str, int]:
        """
        Get candidate statistics

        Returns:
            Dict with counts by status
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT status, COUNT(*) as count
            FROM candidates
            GROUP BY status
        """
        )

        rows = cursor.fetchall()
        conn.close()

        stats = {"pending_review": 0, "approved": 0, "rejected": 0}

        for row in rows:
            stats[row[0]] = row[1]

        return stats
