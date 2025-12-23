# src/agents/sql/sql_generation/generator.py
"""
SQL Generation Service
Adapted from modules/sql_generation.py for LangGraph integration
"""

from typing import Dict, List, Optional, Any
import logging
import re
import json
from openai import AzureOpenAI

from src.agents.sql.schemas import TemplateMatch, SQLValidation
from src.agents.sql.config import get_sql_settings

logger = logging.getLogger(__name__)


# ============================================================================
# HELPER FUNCTIONS FOR MULTI-PBM TEMPLATE SUPPORT
# ============================================================================


def build_pbm_filters(entities: Dict[str, List[str]]) -> str:
    """
    Build case-insensitive OR conditions for multiple PBM names.

    Args:
        entities: Dictionary with 'ORG' key containing list of organization names

    Returns:
        SQL fragment like "LOWER(pbm_name) LIKE '%optum%' OR LOWER(pbm_name) LIKE '%ascent%'"

    Example:
        >>> entities = {'ORG': ['OptumRx', 'Ascent', 'Prime', 'Zinc']}
        >>> build_pbm_filters(entities)
        "LOWER(pbm_name) LIKE '%optum%' OR LOWER(pbm_name) LIKE '%ascent%' ..."
    """
    if "ORG" not in entities or not entities["ORG"]:
        return "1=1"

    # Known PBM patterns (case-insensitive matching)
    pbm_keywords = {
        "optum": ["optum", "optumrx", "rxsolutions"],
        "ascent": ["ascent"],
        "prime": ["prime", "prime therapeutics"],
        "zinc": ["zinc"],
        "express scripts": ["express", "express scripts", "esi"],
        "caremark": ["caremark", "cvs caremark"],
    }

    filters = []
    processed_orgs = set()

    for org in entities["ORG"]:
        org_lower = org.lower().strip()

        # Skip if already processed or if it's generic terms
        if org_lower in processed_orgs or org_lower in [
            "pbm",
            "pbm contracts",
            "trino",
            "transaction master",
        ]:
            continue

        # Check if org matches any known PBM keywords
        matched = False
        for pbm_key, keywords in pbm_keywords.items():
            if any(keyword in org_lower for keyword in keywords):
                filters.append(f"LOWER(pbm_name) LIKE '%{pbm_key}%'")
                processed_orgs.add(pbm_key)
                matched = True
                break

        # If no match, use the org name directly
        if not matched:
            # Extract key words (ignore common words)
            words = re.findall(r"\b[a-z]+\b", org_lower)
            key_words = [
                w
                for w in words
                if w not in ["inc", "llc", "corp", "the", "and", "of", "for"]
            ]
            if key_words:
                filters.append(f"LOWER(pbm_name) LIKE '%{key_words[0]}%'")
                processed_orgs.add(key_words[0])

    if not filters:
        return "1=1"

    return " OR ".join(filters)


def extract_quarter_count(entities: Dict[str, List[str]], context: str = "") -> int:
    """
    Extract the number of quarters requested from entities or context.

    Args:
        entities: NER entities dictionary
        context: Additional context string (normalized_query or intent)

    Returns:
        Number of quarters (default: 9)

    Examples:
        "last 9 quarters" → 9
        "over the past year" → 4
        "last 18 months" → 6
        "last 2 years" → 8
    """
    # Check DATE entities first
    if "DATE" in entities:
        for date_str in entities["DATE"]:
            date_lower = date_str.lower()

            # Look for explicit quarter counts
            quarter_match = re.search(r"(\d+)\s*quarters?", date_lower)
            if quarter_match:
                return int(quarter_match.group(1))

            # Look for month counts (convert to quarters)
            month_match = re.search(r"(\d+)\s*months?", date_lower)
            if month_match:
                months = int(month_match.group(1))
                return max(1, months // 3)

            # Look for year counts (convert to quarters)
            year_match = re.search(r"(\d+)\s*years?", date_lower)
            if year_match:
                years = int(year_match.group(1))
                return years * 4

    # Check context string
    context_lower = context.lower()

    # Explicit quarter mentions
    if "nine quarters" in context_lower or "9 quarters" in context_lower:
        return 9
    if "eight quarters" in context_lower or "8 quarters" in context_lower:
        return 8
    if "six quarters" in context_lower or "6 quarters" in context_lower:
        return 6
    if "four quarters" in context_lower or "4 quarters" in context_lower:
        return 4

    # Time period conversions
    if "last year" in context_lower or "past year" in context_lower:
        return 4
    if "last 18 months" in context_lower:
        return 6
    if "last 2 years" in context_lower or "past 2 years" in context_lower:
        return 8
    if "last 3 years" in context_lower or "past 3 years" in context_lower:
        return 12

    # Default: 9 quarters (a bit over 2 years)
    return 9


def normalize_brand_name(brand_name: str) -> str:
    """
    Normalize brand name for SQL LIKE matching.

    Args:
        brand_name: Raw brand name from entities

    Returns:
        Normalized brand name (lowercase, no special chars except spaces)

    Example:
        >>> normalize_brand_name("Rofloxisolo®")
        "rofloxisolo"
    """
    # Remove special characters but keep letters and spaces
    normalized = re.sub(r"[^a-zA-Z0-9\s]", "", brand_name)
    # Convert to lowercase and strip whitespace
    normalized = normalized.lower().strip()
    return normalized


def fill_multi_pbm_template(
    template: Dict[str, Any], entities: Dict[str, List[str]], query: str = ""
) -> str:
    """
    Fill the multi-PBM rebate trend template with parameters.

    Args:
        template: Template dictionary with sql_template
        entities: NER entities
        query: Original normalized query (for context)

    Returns:
        Filled SQL query string
    """
    sql = template["sql_template"]

    # Extract and fill brand_name
    brand_name = entities.get("PRODUCT", [""])[0] if "PRODUCT" in entities else ""
    if not brand_name:
        brand_name = entities.get("BRAND", [""])[0] if "BRAND" in entities else ""
    brand_name = normalize_brand_name(brand_name)
    sql = sql.replace("{{brand_name}}", brand_name)

    # Build and fill pbm_filters
    pbm_filters = build_pbm_filters(entities)
    sql = sql.replace("{{pbm_filters}}", pbm_filters)

    # Extract and fill quarter_count
    quarter_count = extract_quarter_count(entities, query)
    sql = sql.replace("{{quarter_count}}", str(quarter_count))

    logger.info(
        f"✅ Filled multi-PBM template: brand={brand_name}, quarters={quarter_count}"
    )
    logger.debug(f"   PBM filters: {pbm_filters}")

    return sql


# ============================================================================
# MAIN SQL GENERATION SERVICE
# ============================================================================


class SQLGenerationService:
    """
    SQL generation service using template filling or LLM fallback

    Adapted from your existing sql_generation.py module
    """

    def __init__(
        self, enable_llm_fallback: bool = True, llm_model: str = "gpt-4o-mini"
    ):
        """
        Initialize SQL generation service

        Args:
            enable_llm_fallback: Enable LLM fallback for unseen queries
            llm_model: LLM model to use for fallback
        """
        self.enable_llm_fallback = enable_llm_fallback
        self.llm_model = llm_model

        # Initialize Azure OpenAI client for LLM fallback
        settings = get_sql_settings()
        if enable_llm_fallback:
            self.client = AzureOpenAI(
                api_key=settings.SQL_OPENAI_API_KEY or settings.OPENAI_API_KEY,
                api_version=settings.SQL_OPENAI_API_VERSION,
                azure_endpoint=settings.SQL_OPENAI_API_ENDPOINT
                or settings.OPENAI_API_ENDPOINT,
            )
            self.deployment = settings.SQL_OPENAI_DEPLOYMENT or settings.DEPLOYMENT_ID

        # Load templates for SQL generation
        self.templates = self._load_templates()

        logger.info(
            f"SQL generation service initialized (LLM fallback: {enable_llm_fallback})"
        )

    def generate(
        self, template_match: TemplateMatch, entities: Dict[str, List[str]], query: str
    ) -> str:
        """
        Generate SQL query from template or using LLM fallback

        Args:
            template_match: Template matching result
            entities: Extracted entities
            query: Original normalized query

        Returns:
            Generated SQL query string
        """
        if template_match.method == "template" and template_match.confidence >= 0.75:
            logger.info(f"Generating SQL from template: {template_match.template_id}")
            return self._fill_template(template_match, entities, query)
        else:
            if not self.enable_llm_fallback:
                raise ValueError("No template match and LLM fallback is disabled")

            logger.info("Using LLM fallback for SQL generation")
            return self._llm_generate(query, entities)

    def validate(self, sql_query: str) -> SQLValidation:
        """
        Validate SQL query for syntax and security

        Args:
            sql_query: SQL query to validate

        Returns:
            SQLValidation result
        """
        errors = []
        warnings = []

        # Basic syntax validation
        if not sql_query or not sql_query.strip():
            errors.append("Empty SQL query")
            return SQLValidation(
                is_valid=False, errors=errors, warnings=warnings, complexity="SIMPLE"
            )

        sql_upper = sql_query.upper()

        # Check for dangerous operations
        dangerous_keywords = ["DROP", "DELETE", "TRUNCATE", "ALTER", "CREATE"]
        for keyword in dangerous_keywords:
            if keyword in sql_upper:
                errors.append(f"Dangerous operation detected: {keyword}")

        # Check for required keywords
        if "SELECT" not in sql_upper:
            errors.append("Query must contain SELECT statement")

        # Check for FROM clause
        if "FROM" not in sql_upper:
            warnings.append("Query missing FROM clause")

        # Determine complexity
        complexity = self._assess_complexity(sql_query)

        is_valid = len(errors) == 0

        return SQLValidation(
            is_valid=is_valid, errors=errors, warnings=warnings, complexity=complexity
        )

    def _fill_template(
        self,
        template_match: TemplateMatch,
        entities: Dict[str, List[str]],
        query: str = "",
    ) -> str:
        """
        Fill template with extracted entities

        Args:
            template_match: Matched template info
            entities: NER entities
            query: Original normalized query (for context in special templates)
        """
        # Get template from loaded templates
        template_data = self.templates.get(template_match.template_id)
        if not template_data:
            raise ValueError(f"Template not found: {template_match.template_id}")

        # SPECIAL HANDLING: Multi-PBM template
        if template_match.template_id == "trino_multi_pbm_rebate_trend":
            logger.info("🎯 Using special multi-PBM template handler")
            return fill_multi_pbm_template(template_data, entities, query)

        # STANDARD TEMPLATE FILLING (existing logic)
        sql_template = template_data.get("sql_template", "")

        # Extract entity mapping
        entity_map = self._create_entity_mapping(entities)

        # Replace placeholders in template
        sql_query = sql_template
        for entity_type, entity_value in entity_map.items():
            placeholder = f"{{{{{entity_type}}}}}"
            # LOWERCASE the entity value for case-insensitive matching
            entity_value_lower = entity_value.lower()
            # Case-insensitive replacement
            sql_query = re.sub(
                re.escape(placeholder),
                entity_value_lower,
                sql_query,
                flags=re.IGNORECASE,
            )

        # NORMALIZE SQL - Remove inappropriate line breaks
        sql_query = re.sub(r"\s+", " ", sql_query)
        sql_query = sql_query.strip()

        logger.info(f"Filled template with entities: {entity_map}")
        logger.debug(f"Filled template SQL: {sql_query[:100]}...")
        return sql_query

    def _llm_generate(self, query: str, entities: Dict[str, List[str]]) -> str:
        """
        Generate SQL using LLM fallback

        This is your existing LLM generation logic
        """
        settings = get_sql_settings()

        # Create prompt for LLM
        system_prompt = self._create_system_prompt()
        user_prompt = self._create_user_prompt(query, entities)

        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=settings.SQL_LLM_TEMPERATURE,
                max_completion_tokens=settings.SQL_LLM_MAX_TOKENS,
            )

            sql_query = response.choices[0].message.content

            # Extract SQL from markdown if present
            sql_query = self._extract_sql_from_response(sql_query)

            logger.debug(f"LLM generated SQL: {sql_query[:100]}...")
            return sql_query

        except Exception as e:
            logger.error(f"LLM generation failed: {str(e)}")
            raise

    def _create_entity_mapping(self, entities: Dict[str, List[str]]) -> Dict[str, str]:
        """
        Create entity type to value mapping with smart entity value cleaning

        Maps NER entity types to template placeholder names and cleans entity values
        """
        mapping = {}

        # Map NER entity types to template placeholders
        type_mapping = {
            "PRODUCT": "brand_name",
            "BRAND": "brand_name",
            "ORG": "pbm_name",
            "DATE": "quarter",
            "METRIC": "measure",
        }

        for ner_type, entity_list in entities.items():
            if entity_list:
                template_type = type_mapping.get(ner_type, ner_type.lower())
                # Clean the entity value before using it
                raw_value = entity_list[0]
                cleaned_value = self._clean_entity_value(raw_value, ner_type)
                mapping[template_type] = cleaned_value

                # Debug output
                if raw_value != cleaned_value:
                    logger.info(f"  Cleaned entity: '{raw_value}' → '{cleaned_value}'")

        return mapping

    def _clean_entity_value(self, value: str, entity_type: str) -> str:
        """
        Clean entity values by removing common prefixes and normalizing

        Examples:
            "PBM Zinc" → "Zinc"
            "brand Rofloxisolo" → "Rofloxisolo"
            "product Telmisartan" → "Telmisartan"
            "organization CVS" → "CVS"
        """
        if not value:
            return value

        # Common prefixes to remove (case-insensitive)
        prefixes_to_remove = [
            r"\bPBM\b",  # "PBM Zinc" → "Zinc"
            r"\bbrand\b",  # "brand Rofloxisolo" → "Rofloxisolo"
            r"\bproduct\b",  # "product X" → "X"
            r"\borganization\b",  # "organization Y" → "Y"
            r"\bcompany\b",  # "company Z" → "Z"
            r"\bthe\b",  # "the X" → "X"
        ]

        cleaned = value.strip()

        # Remove each prefix
        for prefix in prefixes_to_remove:
            cleaned = re.sub(prefix, "", cleaned, flags=re.IGNORECASE)

        # Clean up extra whitespace
        cleaned = " ".join(cleaned.split())

        return cleaned.strip()

    def _create_system_prompt(self) -> str:
        """Create system prompt for LLM SQL generation"""
        return """You are an expert SQL query generator for pharmaceutical transaction data analysis using Trino/Starburst.

================================================================================
DATABASE SCHEMA
================================================================================

Table: fundae_ai.ai_datasets.transaction_master (157 columns, ~15M rows)
This is a DENORMALIZED table containing all transaction data - NO JOINS NEEDED for most queries.

--------------------------------------------------------------------------------
KEY COLUMNS BY CATEGORY
--------------------------------------------------------------------------------

PHARMACY BENEFIT MANAGERS (PBMs):
- pbm_id (VARCHAR): PBM unique identifier
- pbm_name (VARCHAR): PBM organization name
    Examples: "OPTUMRX", "CVS CAREMARK", "Express Scripts, Inc.", "Humana Pharmacy Solutions"

PRODUCTS/BRANDS:
- brand_id (VARCHAR): Brand unique identifier
- brand_name (VARCHAR): Drug brand/product name
    Examples: "Rofloxisolo", "Dolrip", "Ceftriaxone", "Telmisartan", "Quadcit"
- ndcname (VARCHAR): NDC product name (alternative identifier)
- package_name (VARCHAR): Package description
- ndc (VARCHAR): 11-digit National Drug Code
- ndc9 (VARCHAR): 9-digit NDC
- ndc11 (VARCHAR): 11-digit NDC

DISTRIBUTION CHANNELS:
- channel_id (VARCHAR): Channel identifier
- channel_name (VARCHAR): Primary channel name
    Examples: "Commercial", "Medicare Part D", "Medicaid", "Mail Order", "Retail"
- channel_name2 (VARCHAR): Secondary channel classification
- channel_group (VARCHAR): Channel grouping

ENTITIES (Healthcare Organizations):
- entity_id (VARCHAR): Entity unique identifier
- entity_name (VARCHAR): Organization name
- entity_type (VARCHAR): Type of entity
    Examples: "PHARMACY", "RETAIL", "OUTPATIENT", "Hospital", "Clinic"
- entity_city (VARCHAR): City location
- entity_state (VARCHAR): State code (e.g., "CA", "NY", "TX")
- entity_zip (VARCHAR): ZIP code

TIME DIMENSIONS:
- period (DATE): Transaction date (YYYY-MM-DD format)
- period_quarter (VARCHAR): Fiscal quarter (e.g., "Q1-2020", "Q3-2024")
- period_month (VARCHAR): Month name (e.g., "Jan-20", "Sep-24")
- period_year (VARCHAR): Year (e.g., "Y-2020", "Y-2024")
- quarter (VARCHAR): Quarter only (e.g., "Q1", "Q3")
- year (VARCHAR): Year only (e.g., "2020", "2024")
- month_in_number (VARCHAR): Month number ("1" to "12")

CONTRACTS & PROGRAMS:
- contract_id (VARCHAR): Contract identifier
- contract_name (VARCHAR): Contract name
- contract_type (VARCHAR): Type of contract
- contract_sub_type (VARCHAR): Contract subtype

GROUP PURCHASING ORGANIZATIONS (GPOs):
- gpo_id (VARCHAR): GPO identifier
- gpo_name (VARCHAR): GPO name
    Examples: "Vizient", "Premier", "HealthTrust"

PAYERS & PLANS:
- payer_id (VARCHAR): Payer identifier
- payer_name (VARCHAR): Payer organization name
- plan_id (VARCHAR): Plan identifier
- plan_name (VARCHAR): Plan name
- plan_type (VARCHAR): Type of plan
- formulary_id (VARCHAR): Formulary identifier
- formulary_name (VARCHAR): Formulary name

WHOLESALERS:
- wholesaler_id (VARCHAR): Wholesaler identifier
- wholesaler_name (VARCHAR): Wholesaler name
    Examples: "CARDINAL HEALTH", "McKesson", "AmerisourceBergen"

METRICS (CRITICAL - PIVOT STRUCTURE):
- measure (VARCHAR): Metric type - MUST BE ONE OF:
    * 'GROSS REVENUE' - Gross revenue in dollars
    * 'BASE REBATE' - Base rebate amount
    * 'ADMIN FEE' - Administrative fees
    * 'QUANTITY' - Transaction quantity in units
    * 'UNITS' - Units dispensed
    * 'NET REVENUE' - Net revenue after rebates
    * 'WAC PRICE' - Wholesale Acquisition Cost
    * 'nrx_units' - New prescription units
    * 'trx_units' - Total prescription units
- measure_type (VARCHAR): "Dollars" or "Quantity"
- value (DECIMAL(38,2)): The numeric value for the measure

TRANSACTION TYPES:
- data_type (VARCHAR): Transaction data type
    Examples: "EDI 867 TXN", "Syndicated Rx TXN", "CO-PAY TXN", "MEDICAID RX TXN"

OTHER KEY COLUMNS:
- claim_id (VARCHAR): Claim identifier
- rx_id (VARCHAR): Prescription identifier
- npi_number (VARCHAR): National Provider Identifier
- therapeutic_code (VARCHAR): Therapeutic classification

================================================================================
CRITICAL SQL GENERATION RULES
================================================================================

1. MEASURE/VALUE PIVOT STRUCTURE (MOST IMPORTANT):
The table uses a measure/value pivot - you CANNOT select columns like "gross_revenue"
or "quantity" directly. You MUST use the pattern:

✅ CORRECT:
SELECT 
    pbm_name,
    SUM(CASE WHEN measure = 'GROSS REVENUE' THEN value ELSE 0 END) AS gross_revenue,
    SUM(CASE WHEN measure = 'QUANTITY' THEN value ELSE 0 END) AS quantity
FROM transaction_master
WHERE measure IN ('GROSS REVENUE', 'QUANTITY')
GROUP BY pbm_name

❌ WRONG:
SELECT pbm_name, gross_revenue, quantity FROM transaction_master

2. ALWAYS FILTER BY MEASURE FIRST:
Include measure filter in WHERE clause BEFORE aggregating:
WHERE measure IN ('GROSS REVENUE', 'BASE REBATE', 'QUANTITY')

3. TEXT COMPARISONS - CASE INSENSITIVE:
✅ WHERE lower(pbm_name) LIKE lower('%optum%')
✅ WHERE lower(brand_name) LIKE lower('%ceftriaxone%')
❌ WHERE pbm_name = 'OPTUMRX'  (may miss case variations)

4. CHECK MULTIPLE PRODUCT COLUMNS:
When searching for products, check both brand_name AND ndcname:
WHERE (lower(brand_name) LIKE '%product%' OR lower(ndcname) LIKE '%product%')

5. DATE/TIME FILTERING:
Use the appropriate period column:
- For date ranges: WHERE period BETWEEN DATE '2024-01-01' AND DATE '2024-12-31'
- For quarters: WHERE period_quarter IN ('Q3-2024', 'Q4-2024')
- For years: WHERE period_year = 'Y-2024' OR year = '2024'

6. TRINO-SPECIFIC RULES:
✅ DO: Use standard SQL functions
✅ DO: Add LIMIT clause (max 10000)
❌ DON'T: Add semicolons at end (Trino rejects them)
❌ DON'T: Use MySQL-specific syntax

7. DATE FUNCTIONS (Trino-specific):
✅ DO USE:
- DATE '2024-01-01' (date literals)
- CURRENT_DATE (current date)
- DATE_ADD('day', 7, period) (add days)
- DATE_ADD('month', 1, period) (add months)
- DATE_DIFF('day', start_date, end_date) (difference)
- DATE_TRUNC('quarter', period) (truncate to quarter)
- DATE_TRUNC('month', period) (truncate to month)

❌ DON'T USE:
- ADD_MONTHS() (doesn't exist - use DATE_ADD instead)
- DATEADD() (SQL Server syntax)
- INTERVAL syntax varies - use DATE_ADD

8. AGGREGATION PATTERNS:
- Total revenue: SUM(CASE WHEN measure = 'GROSS REVENUE' THEN value ELSE 0 END)
- Total quantity: SUM(CASE WHEN measure = 'QUANTITY' THEN value ELSE 0 END)
- Revenue per unit: Total revenue / NULLIF(Total quantity, 0)

9. RANKING QUERIES:
SELECT 
    brand_name,
    SUM(CASE WHEN measure = 'GROSS REVENUE' THEN value ELSE 0 END) AS revenue
FROM transaction_master
WHERE measure = 'GROSS REVENUE'
    AND period >= DATE '2024-01-01'
GROUP BY brand_name
ORDER BY revenue DESC
LIMIT 5

10. TIME-BASED AGGREGATIONS:
    SELECT 
    period_quarter AS quarter,
    pbm_name,
    SUM(CASE WHEN measure = 'GROSS REVENUE' THEN value ELSE 0 END) AS revenue
    FROM transaction_master
    WHERE measure = 'GROSS REVENUE'
    AND period_year = 'Y-2024'
    GROUP BY period_quarter, pbm_name
    ORDER BY period_quarter, revenue DESC

11. ALWAYS ADD LIMIT:
    Add LIMIT clause at the end (no more than 10000):
    LIMIT 10000

================================================================================
COMMON QUERY PATTERNS
================================================================================

PATTERN 1 - Ranking by Metric:
SELECT 
<grouping_column>,
SUM(CASE WHEN measure = '<MEASURE_NAME>' THEN value ELSE 0 END) AS metric_value
FROM transaction_master
WHERE measure = '<MEASURE_NAME>'
AND <additional_filters>
GROUP BY <grouping_column>
ORDER BY metric_value DESC
LIMIT <top_n>

PATTERN 2 - Multi-Metric Aggregation:
SELECT 
<grouping_columns>,
SUM(CASE WHEN measure = 'GROSS REVENUE' THEN value ELSE 0 END) AS gross_revenue,
SUM(CASE WHEN measure = 'BASE REBATE' THEN value ELSE 0 END) AS base_rebate,
SUM(CASE WHEN measure = 'QUANTITY' THEN value ELSE 0 END) AS quantity
FROM transaction_master
WHERE measure IN ('GROSS REVENUE', 'BASE REBATE', 'QUANTITY')
AND <filters>
GROUP BY <grouping_columns>

PATTERN 3 - Time Series:
SELECT 
period_quarter,
SUM(CASE WHEN measure = 'GROSS REVENUE' THEN value ELSE 0 END) AS revenue
FROM transaction_master
WHERE measure = 'GROSS REVENUE'
AND period_year = 'Y-2024'
GROUP BY period_quarter
ORDER BY period_quarter

PATTERN 4 - Filtering with Multiple Dimensions:
SELECT 
brand_name,
pbm_name,
SUM(CASE WHEN measure = 'GROSS REVENUE' THEN value ELSE 0 END) AS revenue
FROM transaction_master
WHERE measure = 'GROSS REVENUE'
AND lower(brand_name) LIKE '%<brand>%'
AND lower(channel_name) LIKE '%<channel>%'
AND period >= DATE '2024-01-01'
GROUP BY brand_name, pbm_name
ORDER BY revenue DESC
LIMIT 100

================================================================================
RESPONSE FORMAT
================================================================================

Generate ONLY the SQL query. Do not include:
- Explanations
- Markdown code fences (```sql)
- Comments
- Semicolons at the end

Return clean, executable Trino SQL only."""

    def _create_user_prompt(self, query: str, entities: Dict[str, List[str]]) -> str:
        """Create user prompt with query and entities"""
        entity_str = "\n".join(
            [
                f"- {entity_type}: {', '.join(values)}"
                for entity_type, values in entities.items()
                if values
            ]
        )

        return f"""Generate a SQL query for this request:

Query: {query}

Extracted Entities:
{entity_str if entity_str else "None"}

Generate the SQL query:"""

    def _extract_sql_from_response(self, response: str) -> str:
        """Extract SQL from LLM response (remove markdown, explanations)"""
        # Remove markdown code blocks
        sql = re.sub(r"```sql\n", "", response)
        sql = re.sub(r"```\n?", "", sql)

        # Remove comments
        sql = re.sub(r"--.*$", "", sql, flags=re.MULTILINE)

        # Remove trailing semicolons (Trino doesn't accept them)
        sql = sql.strip()
        while sql.endswith(";"):
            sql = sql[:-1].strip()

        return sql

    def _assess_complexity(self, sql_query: str) -> str:
        """Assess SQL query complexity"""
        sql_upper = sql_query.upper()

        # Count complexity indicators
        joins = sql_upper.count("JOIN")
        subqueries = sql_upper.count("SELECT") - 1  # Subtract main SELECT
        aggregations = (
            sql_upper.count("SUM(")
            + sql_upper.count("COUNT(")
            + sql_upper.count("AVG(")
            + sql_upper.count("MAX(")
            + sql_upper.count("MIN(")
        )

        complexity_score = joins * 2 + subqueries * 3 + aggregations

        if complexity_score == 0:
            return "SIMPLE"
        elif complexity_score <= 3:
            return "MEDIUM"
        elif complexity_score <= 6:
            return "COMPLEX"
        else:
            return "VERY_COMPLEX"

    def _load_templates(self) -> Dict[str, Any]:
        """Load templates from JSON file"""
        settings = get_sql_settings()
        try:
            with open(settings.SQL_TEMPLATES_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Handle both formats:
            # 1. {"version": "...", "templates": [...]}
            # 2. Direct list [...]
            if isinstance(data, dict):
                templates_list = data.get("templates", [])
            elif isinstance(data, list):
                templates_list = data
            else:
                logger.error(f"Unexpected templates file format: {type(data)}")
                return {}

            # Convert list to dict keyed by template_id
            templates_dict = {}
            for template in templates_list:
                if isinstance(template, dict) and template.get("is_active", True):
                    template_id = template.get("query_id")
                    if template_id:
                        templates_dict[template_id] = template

            logger.info(f"✅ Loaded {len(templates_dict)} active templates")
            return templates_dict

        except FileNotFoundError:
            logger.error(f"Templates file not found: {settings.SQL_TEMPLATES_FILE}")
            return {}
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in templates file: {str(e)}")
            return {}
        except Exception as e:
            logger.error(f"Failed to load templates: {str(e)}")
            return {}
