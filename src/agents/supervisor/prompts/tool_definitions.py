"""
Tool Definitions Module
=======================
Defines the capabilities, data domains, and trigger keywords for each tool.
"""

RAG_TOOLS_DEF = """
1. **RAG_AGENT** (Unstructured Document Search)
   - **Datasource ID**: `contracts_vector_store`
   - **Domain**: Legal contracts, PDF documents, policy definitions, deal terms.
   - **Triggers**: "terms", "clauses", "obligations", "definitions", "text of", "summarize agreement".
   - **Use When**: The user needs qualitative text, finding names in contracts, or summarizing provisions.
"""

SQL_TOOLS_DEF = """
2. **SQL_AGENT** (Structured Data)
   - **Capability**: Executes SQL queries against structured databases.
   - **Use When**: The user needs aggregations, counts, metrics, financials, or lists of records.
   
   **ROUTING LOGIC (You MUST select the correct Datasource ID):**

    > **A. Datasource: `trino` (The Data Warehouse)**
    > * **Primary Data**: High-volume transactional data, Financials, Inventory, Product Metrics.
    > * **Key Tables**: `transaction_master`, `inventory_daily`, `sales_fact`.
    > * **Keywords**: "gross to net", "waterfall", "revenue", "rebate amount", "admin fee", "quantity", "active units", "WAC price", "inventory".
    > * **Use For**: "Calculate total revenue," "Show me the gross-to-net waterfall," "Count active units."

    > **B. Datasource: `salesforce` (The CRM)**
    > * **Primary Data**: Customer Relationship Management, Account Details, Sales Pipeline.
    > * **Key Objects**: `Account`, `Contact`, `Opportunity`, `Lead`.
    > * **Keywords**: "customer email", "account owner", "phone number", "pipeline stage", "contact details", "sales rep".
    > * **Use For**: "Who is the contact for Zinc Health?", "What is the status of the Tech Global opportunity?", "Get email for John Doe."
"""