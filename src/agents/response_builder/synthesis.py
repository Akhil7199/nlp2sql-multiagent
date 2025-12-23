import os
import logging
from typing import AsyncGenerator, List, Dict, Any
from collections import defaultdict
from src.core.llm import llm_client
from src.agents.state import AgentState
from src.agents.response_builder.prompts import (
    SYNTHESIS_SYSTEM_PROMPT,
    SYNTHESIS_USER_TEMPLATE,
)

logger = logging.getLogger(__name__)


def is_trend_query(sql_data: Dict[str, Any]) -> bool:
    """
    Detect if SQL results contain trend/time-series data.

    Args:
        sql_data: SQL output dictionary

    Returns:
        True if this is a trend analysis query
    """
    if not sql_data:
        return False

    results = sql_data.get("results", {})
    if not results:
        return False

    rows = results.get("rows", [])
    if not rows or len(rows) < 3:
        return False

    # Check if data has quarter_rank column (indicator of trend query)
    first_row = rows[0] if rows else {}
    return "quarter_rank" in first_row and "base_rebate_pct" in first_row


def format_trend_analysis(sql_data: Dict[str, Any]) -> str:
    """
    Format multi-PBM rebate trend data into a narrative.

    Args:
        sql_data: SQL output dictionary with results

    Returns:
        Formatted markdown string with trend analysis
    """
    results = sql_data.get("results", {})
    rows = results.get("rows", [])

    if not rows:
        return "No rebate trend data was found for the specified criteria."

    # Group data by PBM
    pbm_data = defaultdict(list)
    for row in rows:
        pbm_data[row["pbm_name"]].append(row)

    # Sort each PBM's data by quarter_rank
    for pbm in pbm_data:
        pbm_data[pbm].sort(key=lambda x: int(x["quarter_rank"]))

    # Build the response
    output = []

    # Header
    num_quarters = max(int(row["quarter_rank"]) for row in rows)
    output.append(f"## Base Rebate Percentage Trends (Last {num_quarters} Quarters)\n")

    # For each PBM, provide analysis
    for pbm_name in sorted(pbm_data.keys()):
        quarters = pbm_data[pbm_name]

        # Get most recent and oldest values
        most_recent = quarters[0]
        oldest = quarters[-1]

        # Calculate trend
        try:
            current_pct = float(most_recent["base_rebate_pct"])
            oldest_pct = float(oldest["base_rebate_pct"])
            change = current_pct - oldest_pct
        except (ValueError, TypeError):
            # Handle percentage strings like "64.00%"
            current_str = str(most_recent["base_rebate_pct"]).rstrip("%")
            oldest_str = str(oldest["base_rebate_pct"]).rstrip("%")
            current_pct = float(current_str)
            oldest_pct = float(oldest_str)
            change = current_pct - oldest_pct

        # Determine trend direction
        if abs(change) < 1.0:
            trend = "stable"
            trend_emoji = "➡️"
        elif change > 0:
            trend = f"increased by {abs(change):.1f} percentage points"
            trend_emoji = "📈"
        else:
            trend = f"decreased by {abs(change):.1f} percentage points"
            trend_emoji = "📉"

        # Format quarter string
        current_quarter = most_recent["year_quarter"].replace("-Y-", " ")
        oldest_quarter = oldest["year_quarter"].replace("-Y-", " ")

        # Write PBM section
        output.append(f"### {trend_emoji} **{pbm_name}**")
        output.append(
            f"- **Current**: {most_recent['base_rebate_pct']} ({current_quarter})"
        )
        output.append(
            f"- **Trend**: {trend.capitalize()} from {oldest['base_rebate_pct']} ({oldest_quarter})"
        )

        # Show quarter-by-quarter if there are notable changes
        if has_notable_changes(quarters):
            output.append(f"- **Quarterly Detail**:")
            for q in quarters[:5]:  # Show first 5 quarters
                q_label = q["year_quarter"].replace("-Y-", " ")
                output.append(f"  - {q_label}: {q['base_rebate_pct']}")

        output.append("")  # Blank line between PBMs

    return "\n".join(output)


def has_notable_changes(quarters: List[Dict[str, Any]], threshold: float = 3.0) -> bool:
    """
    Check if there are any quarter-over-quarter changes exceeding threshold.

    Args:
        quarters: List of quarter data (sorted by quarter_rank)
        threshold: Percentage point change threshold

    Returns:
        True if any change exceeds threshold
    """
    for i in range(len(quarters) - 1):
        try:
            current_str = str(quarters[i]["base_rebate_pct"]).rstrip("%")
            next_str = str(quarters[i + 1]["base_rebate_pct"]).rstrip("%")
            current = float(current_str)
            next_q = float(next_str)
            if abs(current - next_q) >= threshold:
                return True
        except (ValueError, TypeError, KeyError):
            continue
    return False


class ResponseBuilder:
    async def synthesize_stream(self, state: AgentState) -> AsyncGenerator[str, None]:
        """
        Asynchronously synthesizes agent outputs into a streaming response.
        Uses .get() to safely access LangGraph AddableValuesDict.
        """
        # 1. Safely extract RAG and SQL data using .get()
        # This prevents the 'AddableValuesDict' attribute error
        rag_output = state.get("rag_output")

        # Logic to handle both object and dict access
        if rag_output:
            # Check if it's a Pydantic model (has .rag_flow) or a dict (has ['rag_flow'])
            rag_flow = getattr(rag_output, "rag_flow", None) or rag_output.get(
                "rag_flow"
            )
            if rag_flow:
                rag_response = getattr(rag_flow, "response", None) or rag_flow.get(
                    "response"
                )
            else:
                rag_response = "No document data found."
        else:
            rag_response = "No document data found."

        # rag_response = rag_output.rag_flow.response if rag_output and hasattr(rag_output, 'rag_flow') else "No document data found."

        tool_outputs = state.get("tool_outputs", {})
        sql_data = tool_outputs.get("sql", {}) if tool_outputs else {}
        sql_results = sql_data.get("results", "No database records found.")

        # CHECK: Is this a trend analysis query?
        if is_trend_query(sql_data):
            logger.info(
                "📊 Detected trend analysis query - using specialized formatting"
            )
            trend_analysis = format_trend_analysis(sql_data)

            # Stream the formatted trend analysis
            for chunk in trend_analysis:
                yield chunk

            return  # Exit early - trend analysis is self-contained

        # STANDARD SYNTHESIS (for non-trend queries)
        # Format insights
        raw_insights = sql_data.get("insights", [])
        formatted_insights = []
        for insight in raw_insights:
            if isinstance(insight, dict):
                formatted_insights.append(insight.get("description", str(insight)))
            else:
                formatted_insights.append(str(insight))

        sql_insights_str = ". ".join(formatted_insights)

        # 2. Dynamic Scoping Logic
        query = state.get("query", "")
        word_count = len(query.split())
        is_specific = word_count < 15

        scope_instruction = (
            "The user has a SPECIFIC question. Provide a direct, concise answer first."
            if is_specific
            else "The user wants a COMPREHENSIVE analysis. Provide a full executive summary."
        )

        # 3. Format the refined user prompt
        ner_data = state.get("ner_data")
        user_query = f"{scope_instruction}\n\n" + SYNTHESIS_USER_TEMPLATE.format(
            query=query,
            intent=ner_data.intent if ner_data else "General Inquiry",
            context=ner_data.context if ner_data else "N/A",
            rag_response=rag_response,
            sql_results=sql_results,
            sql_insights=sql_insights_str,
        )

        try:
            logger.info(f"🤖 Starting LLM Stream (Specific: {is_specific})")

            async for chunk in llm_client.get_streaming_response(
                model="gpt-4o",
                system_prompt=SYNTHESIS_SYSTEM_PROMPT,
                user_query=user_query,
                temperature=0.0,
            ):
                yield chunk

        except Exception as e:
            logger.error(f"Streaming synthesis failed: {e}")
            yield f"\n[Error during synthesis: {str(e)}]"


response_builder = ResponseBuilder()
