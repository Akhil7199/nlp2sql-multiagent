"""
Agent Enums
===========

This module defines the standard enumerations used across the RIAA Prime agents.
Centralizing these prevents "magic strings" and ensures consistency.
"""

from enum import Enum


class AgentStatus(str, Enum):
    """Tracks the success/failure state of any agent execution."""

    SUCCESS = "Success"
    FAILURE = "Failure"
    PENDING = "Pending"


class ExecutionMode(str, Enum):
    """Defines how the Orchestrator schedules tasks."""

    PARALLEL = "Parallel"  # Run RAG and SQL at the same time
    SEQUENTIAL = "Sequential"  # Run one after the other
    SINGLE = "Single"  # Only run one tool


class EntityLabel(str, Enum):
    """
    Standardizes the types of entities the NER agent can extract.
    Updated to include specific business entities for RIAA Prime.
    """

    GOVT = "GOVT"  # e.g., "Department of Defense"
    PRODUCT = "PRODUCT"  # e.g., "Pro-X Laptop"
    ORG = "ORG"  # e.g., "Tech Global Inc"
    BRAND = "BRAND"  # e.g., "ThinkPad", "Galaxy"
    HUMAN = "HUMAN"  # e.g., "John Doe", "CEO"
    DATE = "DATE"  # e.g., "last month"
    METRIC = "METRIC"  # e.g., "revenue", "active units"


class SQLComplexity(str, Enum):
    """SQL query complexity levels for performance monitoring."""

    SIMPLE = "SIMPLE"
    MEDIUM = "MEDIUM"
    COMPLEX = "COMPLEX"
    VERY_COMPLEX = "VERY_COMPLEX"


class SQLIntent(str, Enum):
    """SQL query intent types for template matching."""

    AGGREGATION = "aggregation"
    RANKING = "ranking"
    COMPARISON = "comparison"
    TREND_ANALYSIS = "trend_analysis"
    DATA_LOOKUP = "data_lookup"
    FILTERING = "filtering"
    COUNT = "count"
    SUM = "sum"
    AVERAGE = "average"


class TemplateMatchMethod(str, Enum):
    """Template matching method used."""

    TEMPLATE = "template"
    LLM_FALLBACK = "llm_fallback"


class InsightType(str, Enum):
    """Data insight types."""

    DISTRIBUTION = "distribution"
    RANKING = "ranking"
    COMPARISON = "comparison"
    ANOMALY = "anomaly"
    TREND = "trend"
