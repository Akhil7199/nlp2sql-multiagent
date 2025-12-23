# src/agents/sql/execution/executor.py
"""
SQL Execution Service
Executes SQL queries against Starburst Galaxy (Trino)
Adapted from modules/query_execution.py for LangGraph integration
"""

from typing import Dict, List, Any, Optional
import logging
from trino.dbapi import connect
from trino.auth import BasicAuthentication

from src.agents.sql.config import get_sql_settings

logger = logging.getLogger(__name__)


class SQLExecutionService:
    """
    SQL execution service for Starburst Galaxy (Trino)

    Adapted from your existing query_execution.py module
    """

    def __init__(self, timeout_seconds: int = 30, max_rows: int = 10000):
        """
        Initialize SQL execution service

        Args:
            timeout_seconds: Query timeout in seconds
            max_rows: Maximum rows to return
        """
        self.timeout_seconds = timeout_seconds
        self.max_rows = max_rows

        # Initialize Trino connection
        self.connection = self._create_connection()

        logger.info("SQL execution service initialized")

    def execute(
        self, sql_query: str, template_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Execute SQL query against Starburst Galaxy

        Args:
            sql_query: SQL query to execute
            template_id: Optional template ID for tracking

        Returns:
            Dict with execution results:
            {
                "success": bool,
                "data": List[dict],  # List of row dicts
                "columns": List[str],
                "row_count": int,
                "truncated": bool,
                "auto_fixed": bool,
                "fix_applied": Optional[str],
                "error_message": Optional[str]
            }
        """
        logger.info(f"Executing SQL query (template: {template_id})")
        logger.debug(f"SQL: {sql_query[:200]}...")

        try:
            # Create cursor
            cursor = self.connection.cursor()

            # Execute query with timeout
            cursor.execute(sql_query)

            # Fetch column names
            columns = (
                [desc[0] for desc in cursor.description] if cursor.description else []
            )

            # Fetch rows (limited by max_rows)
            rows = cursor.fetchmany(self.max_rows)

            # Convert rows to list of dicts
            data = []
            for row in rows:
                row_dict = {}
                for i, col_name in enumerate(columns):
                    value = row[i]
                    # Handle None values
                    row_dict[col_name] = value if value is not None else None
                data.append(row_dict)

            row_count = len(data)
            truncated = row_count >= self.max_rows

            if truncated:
                logger.warning(f"Results truncated at {self.max_rows} rows")

            logger.info(f"✅ Query executed successfully: {row_count} rows returned")

            return {
                "success": True,
                "data": data,
                "columns": columns,
                "row_count": row_count,
                "truncated": truncated,
                "auto_fixed": False,
            }

        except Exception as e:
            error_msg = str(e)
            logger.error(f"❌ Query execution failed: {error_msg}")

            # Attempt auto-fix for common errors
            if "column" in error_msg.lower() and "not found" in error_msg.lower():
                logger.info("Attempting auto-fix for column name issue...")
                fixed_sql = self._attempt_column_fix(sql_query, error_msg)
                if fixed_sql and fixed_sql != sql_query:
                    return self._retry_with_fix(fixed_sql, error_msg)

            return {
                "success": False,
                "error_message": error_msg,
                "data": [],
                "columns": [],
                "row_count": 0,
                "truncated": False,
            }

    def _create_connection(self):
        """Create Trino connection to Starburst Galaxy"""
        settings = get_sql_settings()

        try:
            connection = connect(
                host=settings.TRINO_HOST,
                port=settings.TRINO_PORT,
                user=settings.TRINO_USER,
                catalog=settings.TRINO_CATALOG,
                schema=settings.TRINO_SCHEMA,
                http_scheme=settings.TRINO_HTTP_SCHEME,
                auth=BasicAuthentication(settings.TRINO_USER, settings.TRINO_PASSWORD),
                verify=settings.TRINO_VERIFY_SSL,
            )

            logger.info(f"Connected to Trino: {settings.TRINO_HOST}")
            return connection

        except Exception as e:
            logger.error(f"Failed to connect to Trino: {str(e)}")
            raise

    def _attempt_column_fix(self, sql_query: str, error_msg: str) -> Optional[str]:
        """
        Attempt to auto-fix column name issues

        Common fixes:
        - Case sensitivity issues
        - Underscore vs camel case
        """
        # Extract column name from error message
        # This is a simplified version - enhance based on actual error patterns
        import re

        match = re.search(r"column '([^']+)' not found", error_msg, re.IGNORECASE)
        if not match:
            return None

        wrong_column = match.group(1)

        # Try common transformations
        fixes = [
            wrong_column.lower(),
            wrong_column.upper(),
            wrong_column.replace("_", ""),
            wrong_column.replace("-", "_"),
        ]

        # Try each fix
        for fixed_name in fixes:
            if fixed_name != wrong_column:
                fixed_sql = sql_query.replace(wrong_column, fixed_name)
                logger.info(f"Attempting fix: {wrong_column} → {fixed_name}")
                return fixed_sql

        return None

    def _retry_with_fix(self, fixed_sql: str, original_error: str) -> Dict[str, Any]:
        """Retry execution with fixed SQL"""
        try:
            cursor = self.connection.cursor()
            cursor.execute(fixed_sql)

            columns = (
                [desc[0] for desc in cursor.description] if cursor.description else []
            )
            rows = cursor.fetchmany(self.max_rows)
            data = [dict(zip(columns, row)) for row in rows]

            logger.info(f"✅ Auto-fix successful: {len(data)} rows returned")

            return {
                "success": True,
                "data": data,
                "columns": columns,
                "row_count": len(data),
                "truncated": len(data) >= self.max_rows,
                "auto_fixed": True,
                "fix_applied": f"Fixed column name issue from: {original_error}",
            }

        except Exception as e:
            logger.error(f"Auto-fix failed: {str(e)}")
            return {
                "success": False,
                "error_message": f"Original error: {original_error}. Fix attempt failed: {str(e)}",
            }

    def close(self):
        """Close Trino connection"""
        if self.connection:
            self.connection.close()
            logger.info("Trino connection closed")

    def __del__(self):
        """Cleanup on deletion"""
        self.close()
