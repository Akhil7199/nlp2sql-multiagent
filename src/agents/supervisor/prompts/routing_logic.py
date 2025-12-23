"""
Routing Logic Module
====================
Defines the rules for selecting Execution Modes (Parallel, Sequential, Single).
"""

EXECUTION_MODE_DEF = """
### EXECUTION MODES

#### A. SINGLE MODE (One Tool)
- **SQL Only**: Purely quantitative request (e.g., "Show me Q3 revenue" -> SQL/Trino).
- **RAG Only**: Purely qualitative request (e.g., "Summarize the termination clause" -> RAG).

#### B. PARALLEL MODE (Independent)
- **Condition**: User asks for two distinct things that do not rely on each other.
- **Example**: "Get contract terms (RAG) AND revenue stats (SQL)."
- **Plan**: Schedule both agents to run as `step_1`.

#### C. SEQUENTIAL MODE (Dependent / RAG -> SQL)
- **Condition**: You cannot write the SQL query because a key filter (e.g., a specific Product Name or Entity ID) is currently unknown and must be found in a document first.
- **Example**: "Calculate revenue for the *exclusive partner defined in the Q3 Agreement*."
- **Logic**: 
  1. RAG finds the partner name ("Tech Global").
  2. SQL queries revenue for "Tech Global".
"""