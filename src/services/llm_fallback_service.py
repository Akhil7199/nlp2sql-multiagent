"""
LLM Fallback Service for NLP2SQL System - FINAL VERSION
Updated with VERIFIED time column guidance from Trino diagnostics

When template matching fails (confidence < 75%), this service:
1. Validates if query is within scope (pharmaceutical revenue data)
2. If yes: Generates SQL using LLM with comprehensive schema context
3. If no: Returns helpful error message
4. Validates generated SQL for safety
"""

import json
import re
from typing import Dict, Any, Optional, List
from src.core.llm import llm_client
from src.core.config import settings


class LLMFallbackService:
    """
    Fallback SQL generation service using LLM when templates don't match
    """

    # FINAL: Comprehensive database schema with VERIFIED time column guidance
    DATABASE_SCHEMA = """
================================================================================
DATABASE SCHEMA - Starburst Trino (fundae_ai.ai_datasets.transaction_master)
================================================================================

CRITICAL: This is Trino SQL, NOT PostgreSQL or MySQL
- DO NOT use semicolons (;) to end queries
- DO NOT add comments after the query
- Use double quotes for schema/table names, single quotes for strings
- Table name MUST be: "fundae_ai"."ai_datasets"."transaction_master"

--------------------------------------------------------------------------------
KEY COLUMNS (157 total columns)
--------------------------------------------------------------------------------

PHARMACY BENEFIT MANAGERS (PBMs):
- pbm_id (VARCHAR): PBM unique identifier
- pbm_name (VARCHAR): PBM organization name
    Examples: "OPTUMRX", "CVS CAREMARK", "Express Scripts, Inc.", "Ascent Health Solutions"
    ⚠️ WARNING: Case variations exist (OPTUMRX vs OptumRx vs optum rx)

PRODUCTS/BRANDS:
- brand_id (VARCHAR): Brand unique identifier
- brand_name (VARCHAR): Drug brand/product name
    Examples: "Rofloxisolo", "Dolrip", "Ceftriaxone", "Telmisartan"
    ⚠️ WARNING: May have special characters (Rofloxisolo®)
- ndcname (VARCHAR): NDC product name (alternative identifier)
- ndc (VARCHAR): 11-digit National Drug Code
- ndc9 (VARCHAR): 9-digit NDC
- ndc11 (VARCHAR): 11-digit NDC

DISTRIBUTION CHANNELS:
- channel_id (VARCHAR): Channel identifier
- channel_name (VARCHAR): Primary channel name
    Examples: "Commercial", "Medicare Part D", "Medicaid", "Mail Order", "Retail"

================================================================================
⚠️ ⚠️ ⚠️ CRITICAL TIME COLUMNS (READ CAREFULLY!) ⚠️ ⚠️ ⚠️
================================================================================

VERIFIED IN PRODUCTION (December 2024):

✅ PRIMARY TIME COLUMNS (ALWAYS USE THESE):

1. period (DATE) - Transaction date in YYYY-MM-DD format
   - Format: 2024-11-15, 2024-10-20, etc.
   - ✅ RELIABLE: Always populated, no NULLs
   - ✅ USE FOR: Date ranges, latest date detection
   - Example: WHERE period >= DATE '2024-01-01'
   - Example: WHERE YEAR(period) = 2024

2. period_year (VARCHAR) - Year in "Y-YYYY" format
   - Format: "Y-2024", "Y-2023", "Y-2022"
   - ✅ RELIABLE: Always populated
   - ✅ USE FOR: Year filtering, latest year detection
   - Example: WHERE period_year = 'Y-2024'
   - Example: WHERE period_year = (SELECT MAX(period_year) FROM transaction_master)

3. period_quarter (VARCHAR) - Quarter in "QN-YYYY" format
   - Format: "Q1-2024", "Q3-2024", "Q4-2023"
   - ✅ RELIABLE: Always populated
   - ✅ USE FOR: Quarterly filtering
   - Example: WHERE period_quarter = 'Q3-2024'

4. period_month (VARCHAR) - Month-Year format
   - Format: "Jan-24", "Sep-24", "Dec-23"
   - ✅ RELIABLE: Always populated
   - ✅ USE FOR: Monthly filtering

❌ UNRELIABLE TIME COLUMNS (NEVER USE THESE):

5. year (VARCHAR/INTEGER) - Just the year
   - Format: Would be "2024", "2023" if populated
   - ❌ UNRELIABLE: Contains NULL values
   - ❌ VERIFIED: MAX(year) returns NULL in production
   - ❌ NEVER USE: Will cause queries to fail
   - ❌ DO NOT CAST: CAST("year" AS INTEGER) will fail

6. quarter (VARCHAR) - Just the quarter
   - Format: "Q1", "Q3", "Q4"
   - ⚠️ USE WITH CAUTION: Less reliable than period_quarter

7. month_in_number (VARCHAR) - Month number
   - Format: "1", "9", "12"
   - ⚠️ USE WITH CAUTION: Use period_month instead

================================================================================
✅ RECOMMENDED TIME FILTERING PATTERNS (USE THESE EXACTLY)
================================================================================

Pattern 1: Find Latest Year
❌ WRONG:
    SELECT MAX(CAST("year" AS INTEGER)) FROM transaction_master  -- Returns NULL!
    
✅ CORRECT Option A (using period_year):
    SELECT MAX(period_year) FROM transaction_master
    -- Returns: "Y-2024"
    
✅ CORRECT Option B (using period DATE):
    SELECT YEAR(MAX(period)) FROM transaction_master
    -- Returns: 2024

Pattern 2: Filter to Latest Year
❌ WRONG:
    WHERE CAST("year" AS INTEGER) = (SELECT MAX(CAST("year" AS INTEGER)) FROM ...)
    
✅ CORRECT Option A (using period_year):
    WHERE period_year = (SELECT MAX(period_year) FROM transaction_master)
    
✅ CORRECT Option B (using period DATE):
    WHERE YEAR(period) = (SELECT YEAR(MAX(period)) FROM transaction_master)

Pattern 3: Filter to Specific Year
❌ WRONG:
    WHERE year = '2024'  -- NULL column!
    
✅ CORRECT Option A:
    WHERE period_year = 'Y-2024'
    
✅ CORRECT Option B:
    WHERE YEAR(period) = 2024

Pattern 4: Date Range Filtering
✅ CORRECT:
    WHERE period BETWEEN DATE '2024-01-01' AND DATE '2024-12-31'
    
✅ ALSO CORRECT:
    WHERE period >= DATE '2024-01-01' AND period < DATE '2025-01-01'

Pattern 5: Quarter Filtering
✅ CORRECT:
    WHERE period_quarter = 'Q3-2024'
    
✅ ALSO CORRECT:
    WHERE period_quarter IN ('Q1-2024', 'Q2-2024', 'Q3-2024')

Pattern 6: Last N Quarters (Dynamic)
✅ CORRECT:
    WITH ranked AS (
        SELECT 
            *,
            ROW_NUMBER() OVER (PARTITION BY brand_name ORDER BY period_year DESC, period_quarter DESC) AS qtr_rank
        FROM transaction_master
    )
    SELECT * FROM ranked WHERE qtr_rank <= 9

================================================================================
CRITICAL DATA QUALITY NOTES
================================================================================

1. MEASURE NORMALIZATION (MOST IMPORTANT):
   The 'measure' column has INCONSISTENT casing and formatting.
   
   ✅ ALWAYS USE THIS PATTERN:
   WHERE LOWER(REPLACE(measure, '_', ' ')) IN ('gross revenue', 'base rebate', 'admin fee', 'quantity')
   
   ❌ NEVER USE:
   WHERE measure = 'GROSS_REVENUE'  -- Will miss 'Gross Revenue', 'gross revenue'

2. PBM NAME VARIATIONS:
   ✅ ALWAYS USE:
   WHERE LOWER(pbm_name) LIKE '%optum%'
   
   ❌ NEVER USE:
   WHERE pbm_name = 'OptumRx'  -- Will miss OPTUMRX, optum rx

3. BRAND NAME NORMALIZATION:
   ✅ ALWAYS USE:
   WHERE LOWER(brand_name) LIKE '%rofloxisolo%'
   
   ❌ NEVER USE:
   WHERE brand_name = 'Rofloxisolo'  -- May miss 'Rofloxisolo®'

4. MEASURE/VALUE PIVOT STRUCTURE:
   You CANNOT select 'gross_revenue' as a column - it doesn't exist!
   
   ✅ CORRECT:
   SELECT 
       SUM(CASE WHEN LOWER(REPLACE(measure, '_', ' ')) = 'gross revenue' THEN value ELSE 0 END) AS gross_revenue
   FROM transaction_master
   WHERE LOWER(REPLACE(measure, '_', ' ')) = 'gross revenue'
   GROUP BY brand_name

METRICS (CRITICAL - PIVOT STRUCTURE):
- measure (VARCHAR): Metric type with INCONSISTENT CASING
- value (DECIMAL(38,2)): The numeric value for the measure

================================================================================
COMMON QUERY PATTERNS (COPY THESE EXACTLY)
================================================================================

Pattern 1: Total Revenue for Brand in Latest Year
SELECT 
    brand_name,
    MAX(period_year) AS fiscal_year,
    SUM(CASE WHEN LOWER(REPLACE(measure, '_', ' ')) = 'gross revenue' THEN value ELSE 0 END) AS total_revenue
FROM "fundae_ai"."ai_datasets"."transaction_master"
WHERE LOWER(brand_name) LIKE '%brandname%'
    AND period_year = (SELECT MAX(period_year) FROM "fundae_ai"."ai_datasets"."transaction_master")
    AND LOWER(REPLACE(measure, '_', ' ')) = 'gross revenue'
GROUP BY brand_name
LIMIT 10000

Pattern 2: Multi-PBM Quarterly Trend
WITH base_data AS (
    SELECT 
        CASE 
            WHEN LOWER(pbm_name) LIKE '%optum%' THEN 'OptumRx'
            WHEN LOWER(pbm_name) LIKE '%ascent%' THEN 'Ascent'
            WHEN LOWER(pbm_name) LIKE '%prime%' THEN 'Prime Therapeutics'
            WHEN LOWER(pbm_name) LIKE '%zinc%' THEN 'Zinc'
            ELSE pbm_name
        END AS pbm_name_normalized,
        period_quarter,
        period_year,
        LOWER(REPLACE(measure, '_', ' ')) AS measure_normalized,
        SUM(value) AS total_value
    FROM "fundae_ai"."ai_datasets"."transaction_master"
    WHERE LOWER(brand_name) LIKE '%brandname%'
        AND LOWER(REPLACE(measure, '_', ' ')) IN ('gross revenue', 'base rebate')
    GROUP BY pbm_name, period_quarter, period_year, measure
)
SELECT 
    pbm_name_normalized,
    period_quarter,
    period_year,
    SUM(CASE WHEN measure_normalized = 'gross revenue' THEN total_value ELSE 0 END) AS gross_revenue,
    SUM(CASE WHEN measure_normalized = 'base rebate' THEN total_value ELSE 0 END) AS base_rebate
FROM base_data
GROUP BY pbm_name_normalized, period_quarter, period_year
ORDER BY period_year DESC, period_quarter DESC
LIMIT 10000

================================================================================
VALIDATION RULES
================================================================================

1. ✅ ALWAYS add LIMIT clause (max 10000)
2. ✅ ALWAYS use measure normalization: LOWER(REPLACE(measure, '_', ' '))
3. ✅ ALWAYS use case-insensitive matching for pbm_name and brand_name
4. ✅ ALWAYS use period_year or YEAR(period) for year filtering
5. ❌ NEVER use "year" column (contains NULLs)
6. ❌ NEVER use CAST("year" AS INTEGER) (will fail)
7. ❌ NEVER use semicolons (Trino doesn't use them)
8. ❌ NEVER select columns like 'gross_revenue' directly (use CASE WHEN aggregation)

================================================================================
RESPONSE FORMAT
================================================================================

Respond with ONLY a JSON object (no markdown, no explanations):
{
    "sql_query": "your SQL query here",
    "explanation": "brief explanation of what the query does",
    "confidence": 0.0-1.0
}
"""

    # Valid query scopes
    VALID_SCOPES = [
        "pharmaceutical revenue",
        "brand performance",
        "sales data",
        "revenue trends",
        "product comparison",
        "discount analysis",
        "rebate analysis",
        "quarterly/monthly/yearly performance",
        "gross revenue",
        "net revenue",
        "quantity/volume",
    ]

    def __init__(self):
        self.llm_client = llm_client

    def is_query_in_scope(self, query: str) -> Dict[str, Any]:
        """
        Validate if the query is about pharmaceutical revenue data
        """
        query_lower = query.lower()

        # In-scope keywords
        pharmaceutical_keywords = [
            "revenue",
            "sales",
            "brand",
            "product",
            "drug",
            "discount",
            "rebate",
            "gross",
            "net",
            "quantity",
            "quarter",
            "monthly",
            "yearly",
            "performance",
            "trend",
            "compare",
            "margin",
            "price",
            "volume",
            "fee",
            "admin",
            "pbm",
            "channel",
        ]

        # Out-of-scope keywords
        out_of_scope_keywords = [
            "weather",
            "news",
            "stock market",
            "sports",
            "entertainment",
            "movie",
            "music",
            "recipe",
            "travel",
            "hotel",
            "flight",
            "restaurant",
        ]

        # Check out-of-scope first
        for keyword in out_of_scope_keywords:
            if keyword in query_lower:
                return {
                    "in_scope": False,
                    "reason": f"This query appears to be about '{keyword}', which is outside the pharmaceutical revenue data scope.",
                    "suggestion": "I can help you analyze pharmaceutical brand revenue, sales trends, discount analysis, and performance comparisons.",
                }

        # Check in-scope
        in_scope_count = sum(
            1 for keyword in pharmaceutical_keywords if keyword in query_lower
        )

        if in_scope_count >= 1:
            return {
                "in_scope": True,
                "reason": "Query is related to pharmaceutical revenue data",
            }

        # Default to in-scope for ambiguous queries
        return {
            "in_scope": True,
            "reason": "Query appears to be about pharmaceutical data",
        }

    async def generate_sql(
        self, query: str, entities: List[Dict[str, str]], intent: str
    ) -> Dict[str, Any]:
        """
        Generate SQL query using LLM with comprehensive schema
        """
        # Validate scope
        scope_check = self.is_query_in_scope(query)

        if not scope_check["in_scope"]:
            return {
                "sql_query": None,
                "confidence": 0.0,
                "explanation": scope_check["reason"],
                "warnings": [
                    "Query is outside the scope of pharmaceutical revenue data"
                ],
                "suggestion": scope_check.get("suggestion", ""),
                "error": "out_of_scope",
            }

        # Extract entity information
        entity_context = ""
        if entities:
            entity_list = [
                f"- {e.get('text', '')} ({e.get('label', 'UNKNOWN')})" for e in entities
            ]
            entity_context = f"\n\nExtracted Entities:\n" + "\n".join(entity_list)

        # Create SQL generation prompt
        sql_prompt = f"""You are an expert SQL query generator for pharmaceutical revenue data analysis.

User Query: "{query}"

Intent: {intent}{entity_context}

{self.DATABASE_SCHEMA}

Generate a Trino SQL query following ALL the data quality notes and time column rules above.

CRITICAL CHECKLIST (VERIFY BEFORE RESPONDING):
✅ Use period_year or YEAR(period) for year filtering (NOT "year" column)
✅ Use LOWER(REPLACE(measure, '_', ' ')) for ALL measure comparisons
✅ Use LOWER(pbm_name) LIKE '%keyword%' for PBM filtering
✅ Use LOWER(brand_name) LIKE '%keyword%' for brand filtering
✅ Use CASE WHEN aggregations (measure/value pivot structure)
✅ Add ROW_NUMBER() for "last N quarters" queries
✅ Add LIMIT 10000 at the end
✅ NO semicolons
✅ NO comments after the SQL
✅ NEVER reference the "year" column (it's NULL!)

Respond with ONLY a JSON object (no markdown):
{{
    "sql_query": "your SQL query here",
    "explanation": "brief explanation",
    "confidence": 0.0-1.0
}}"""

        try:
            response = await self.llm_client.get_response(
                system_prompt="You are a SQL expert specializing in pharmaceutical data. Generate valid Trino SQL. Respond with JSON only.",
                user_query=sql_prompt,
                temperature=0.0,
            )

            # Clean response
            response = response.strip()
            if response.startswith("```json"):
                response = response[7:]
            if response.startswith("```"):
                response = response[3:]
            if response.endswith("```"):
                response = response[:-3]
            response = response.strip()

            result = json.loads(response)
            sql_query = result.get("sql_query", "")

            # Strip semicolons
            if sql_query:
                sql_query = sql_query.strip()
                while sql_query.endswith(";"):
                    sql_query = sql_query[:-1].strip()
                sql_query = sql_query.replace(";", "")

            # Validate SQL
            validation = self._validate_sql_safety(sql_query)

            if not validation["is_safe"]:
                return {
                    "sql_query": None,
                    "confidence": 0.0,
                    "explanation": "Generated SQL failed safety validation",
                    "warnings": validation["warnings"],
                    "error": "unsafe_sql",
                }

            return {
                "sql_query": sql_query,
                "confidence": result.get("confidence", 0.7),
                "explanation": result.get("explanation", "SQL query generated by LLM"),
                "warnings": validation["warnings"],
                "method": "llm_fallback",
            }

        except json.JSONDecodeError as e:
            print(f"❌ LLM response not valid JSON: {e}")
            return {
                "sql_query": None,
                "confidence": 0.0,
                "explanation": "Failed to parse LLM response",
                "warnings": ["LLM response was not valid JSON"],
                "error": "parse_error",
            }
        except Exception as e:
            print(f"❌ SQL generation failed: {e}")
            return {
                "sql_query": None,
                "confidence": 0.0,
                "explanation": f"SQL generation failed: {str(e)}",
                "warnings": ["An error occurred during SQL generation"],
                "error": "generation_error",
            }

    def _validate_sql_safety(self, sql: str) -> Dict[str, Any]:
        """Validate SQL safety and quality"""
        if not sql or not sql.strip():
            return {"is_safe": False, "warnings": ["Empty SQL query"]}

        sql_upper = sql.upper()
        warnings = []

        # Check for semicolons
        if ";" in sql:
            warnings.append(
                "SQL contains semicolons - removed (Trino doesn't use them)"
            )

        # Dangerous operations
        dangerous_keywords = [
            "DROP",
            "DELETE",
            "TRUNCATE",
            "ALTER",
            "CREATE",
            "INSERT",
            "UPDATE",
            "GRANT",
            "REVOKE",
            "EXEC",
        ]
        for keyword in dangerous_keywords:
            if keyword in sql_upper:
                return {
                    "is_safe": False,
                    "warnings": [f"SQL contains dangerous keyword: {keyword}"],
                }

        # Table reference
        if "transaction_master" not in sql:
            warnings.append("SQL doesn't reference transaction_master table")

        # LIMIT clause
        if "LIMIT" not in sql_upper:
            warnings.append(
                "SQL doesn't have LIMIT clause - adding LIMIT 10000 recommended"
            )

        # CRITICAL: Check for "year" column usage
        if (
            '"YEAR"' in sql.upper()
            or 'CAST("YEAR"' in sql.upper()
            or "CAST(YEAR" in sql.upper()
        ):
            warnings.append(
                "⚠️ CRITICAL: SQL uses 'year' column which contains NULLs - should use period_year or YEAR(period)"
            )

        # Measure normalization
        if "LOWER(REPLACE(measure" not in sql and "measure" in sql_upper:
            warnings.append(
                "⚠️ SQL may not have proper measure normalization - should use LOWER(REPLACE(measure, '_', ' '))"
            )

        # PBM case sensitivity
        if "pbm_name" in sql and "LOWER(pbm_name)" not in sql:
            warnings.append(
                "⚠️ SQL may not have case-insensitive PBM matching - should use LOWER(pbm_name) LIKE"
            )

        # Aggregation check
        if "SUM" in sql_upper and "GROUP BY" not in sql_upper:
            warnings.append(
                "SQL has SUM but no GROUP BY - might cause aggregation errors"
            )

        return {"is_safe": True, "warnings": warnings}


# Singleton instance
llm_fallback_service = LLMFallbackService()
