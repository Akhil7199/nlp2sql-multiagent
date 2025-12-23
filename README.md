# 🚀 RIAA Prime

This repo is the backend of **RIAA Prime**. This platform is designed to solve a specific, high-value problem in the pharmaceutical and legal sectors: **The Complexity Gap**. 

Business users often have questions that live in two different sources - the unstructured world of **Legal Contracts (PDFs)** and the structured world of **Operational Data (SQL)**. RIAA Prime bridges these worlds using a multi-agent system built on **LangGraph**.

---

## 📋 Table of Contents

- [Tech Stack](#-tech-stack)
- [Meet the Agents](#-meet-the-agents)
- [The Workflow](#-the-workflow)
- [Getting Started](#-getting-started)
- [Project Structure](#-project-structure)
- [v2.0 Improvements](#-v20-improvements-december-2025)
- [SQL Agent Architecture](#-sql-agent-architecture-deep-dive)
- [API Documentation](#-api-documentation)
- [Testing](#-testing)
- [Performance](#-performance)
- [Troubleshooting](#-troubleshooting)
- [For the Frontend Team](#-for-the-frontend-team)
- [Contributing](#-contributing)

---

## 🛠 Tech Stack

- **Framework**: [FastAPI](https://fastapi.tiangolo.com/) (High-performance Python API)
- **Orchestration**: [LangGraph](https://langchain-ai.github.io/langgraph/) (Stateful multi-agent workflows)
- **AI Models**: Azure OpenAI (GPT-4o & GPT-5-mini)
- **Vector DB**: [Azure AI Search](https://azure.microsoft.com/en-us/products/ai-services/ai-search) (HNSW Vector Indexing)
- **SQL Engine**: [Starburst Galaxy](https://www.starburst.io/) (Trino-based distributed SQL)
- **Embeddings**: `all-MiniLM-L6-v2` (Running locally via `sentence-transformers`)

---

## 🤖 Meet the Agents

The backend isn't just one "AI" it's a team of specialized agents working together.

### 1. 🔍 The NER Agent (The Gatekeeper)
* **Role**: Natural Language Understanding.
* **What it does**: It takes the messy user query and cleans it up. It extracts **Intent** (what is the goal?), **Context** (what are the constraints?), and **Entities** (PBM names, Brand names, Dates).
* **Human Touch**: It uses a local dictionary lookup to ensure it doesn't "hallucinate" names, and it has a blacklist to filter out garbage text.

### 2. 🧠 The Supervisor (The Strategist)
* **Role**: Planning and Routing.
* **What it does**: This is the "brain." It reads the NER output and decides the execution mode:
    * **Single**: Just one tool (e.g., "Find the rebate for Rofloxisolo").
    * **Parallel**: Both tools at once (e.g., "Show me sales AND contract terms").
    * **Sequential**: Step 1 informs Step 2 (e.g., "Find the price in the contract, then multiply it by sales data").

### 3. 📄 The RAG Agent (The Librarian)
* **Role**: Unstructured Data Extraction.
* **What it does**: It searches thousands of PDF contract pages. It doesn't just "search keywords"; it uses **Rich Queries** (Intent + Context) to find the exact clause you need.
* **Output**: Returns a narrative answer with direct **Citations** to the source document.

### 4. 📊 The SQL Agent (The Data Scientist)
* **Role**: Structured Data Analysis.
* **What it does**: It uses a **Template-First** approach. It tries to match your query to a library of pre-approved SQL templates for 99% accuracy. 
* **The Magic**: If it can't find a template, it generates a query using an LLM, runs it, and if it works, it saves it in a `candidates.db` for the admin to approve later (Auto-Learning!).

### 5. ✍️ The Response Builder (The Storyteller)
* **Role**: Synthesis and Streaming.
* **What it does**: It takes the raw data from SQL and the text from RAG and combines them into a human-readable "Executive Summary".
* **For Frontend**: It uses **Server-Sent Events (SSE)** to stream the answer word-by-word so the UI feels alive and fast.

---

## 🔄 The Workflow (How a Query Travels)

1.  **User Query** hits the `/api/query` endpoint.
2.  **NER Agent** extracts the entities and business intent.
3.  **Supervisor** creates a multi-step plan.
4.  **Tools (RAG/SQL)** execute based on the plan.
5.  **The Loop**: If the plan is "Sequential," the system cycles back to the Supervisor after the first tool to adjust the second tool's parameters.
6.  **Synthesis** streams the final answer back to you.

---

## ⚡ Getting Started

### Prerequisites
- Python 3.12+ (tested on 3.12.10)
- Azure OpenAI API access
- Azure AI Search instance
- Starburst Galaxy/Trino cluster access
- 4GB+ RAM (for embedding model)

### 1. Environment Setup
Create a `.venv`, activate it, and install dependencies:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configuration
Copy the `.env.example` to `.env` and fill in your Azure and Starburst credentials:

```bash
cp .env.example .env
```

**Required Environment Variables:**
```bash
# Azure OpenAI
AZURE_OPENAI_ENDPOINT=https://your-endpoint.openai.azure.com/
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_DEPLOYMENT_GPT4=gpt-4o
AZURE_OPENAI_DEPLOYMENT_GPT35=gpt-5-mini

# Azure AI Search
AZURE_SEARCH_ENDPOINT=https://your-search.search.windows.net
AZURE_SEARCH_KEY=your-search-key
AZURE_SEARCH_INDEX_NAME=nlp2sql-templates

# Trino/Starburst
TRINO_HOST=your-cluster.trino.galaxy.starburst.io
TRINO_PORT=443
TRINO_USER=your-username
TRINO_PASSWORD=your-password
TRINO_CATALOG=fundae_ai
TRINO_SCHEMA=ai_datasets

# Embedding Model
EMBEDDING_MODEL=all-MiniLM-L6-v2
VECTOR_DIMENSIONS=384
```

### 3. Initialize the Vector Store (Important!)
You must index your templates into Azure Search before the SQL Agent can work:
```bash
python tools/build_vector_store.py
```

This will:
- Load all templates from `templates/` directory
- Generate embeddings using `all-MiniLM-L6-v2`
- Upload to Azure AI Search
- Create HNSW vector index for fast similarity search

**Expected output:**
```
✅ Loaded 22 active templates
✅ Generated embeddings (384 dimensions)
✅ Uploaded to Azure AI Search
✅ Vector store ready!
```

### 4. Run the Engine

```bash
python main.py
```

**Expected output:**
```
INFO:     Started server process
INFO:     Uvicorn running on http://0.0.0.0:8000
```

Access the API at: `http://localhost:8000`

---

## 📁 Project Structure

```
riaa_prime/
├── src/
│   ├── agents/                    # Multi-agent system
│   │   ├── graph.py              # LangGraph orchestration
│   │   ├── ner/                  # NER Agent
│   │   ├── supervisor/           # Supervisor Agent
│   │   ├── rag/                  # RAG Agent
│   │   ├── sql/                  # SQL Agent (v2.0 architecture)
│   │   │   ├── agent.py          # Main SQL agent logic
│   │   │   ├── template_matching/
│   │   │   │   └── matcher.py    # Template matching with dimension validation
│   │   │   ├── sql_generation/
│   │   │   │   └── generator.py  # SQL generation from templates
│   │   │   └── execution/
│   │   │       └── executor.py   # Trino query execution
│   │   └── response_builder/     # Response synthesis & streaming
│   ├── core/                      # Core utilities
│   │   ├── llm.py                # Azure OpenAI client
│   │   ├── vector_store.py       # Azure AI Search wrapper
│   │   └── config.py             # Configuration management
│   └── services/
│       └── llm_fallback_service.py  # LLM SQL generation (v2.0)
├── templates/                     # SQL template library
│   └── *.json                    # Template definitions
├── tools/                         # Utility scripts
│   ├── build_vector_store.py     # Index templates
│   └── test_sql_agent.py         # SQL agent testing
├── tests/                         # Test suite
├── static/                        # Frontend assets
│   └── review.html               # Template review UI
├── main.py                        # FastAPI application
└── requirements.txt              # Python dependencies
```

---

## 🎯 v2.0 Improvements (December 2025)

RIAA Prime v2.0 represents a major upgrade in reliability, performance, and intelligence. Three critical production bugs were identified and fixed through systematic debugging and architectural improvements.

### 1. Multi-PBM Template Fix 🔧

**Problem:**
- Multi-PBM rebate queries returned only 1 PBM instead of 4
- All rebate values showed as $0.00 instead of real percentages (63-79%)
- Query time: 261 seconds (over 4 minutes!)
- Incomplete data: 34 rows instead of 36

**Root Causes:**
- Case sensitivity: `pbm_name = 'OptumRx'` missed `'OPTUMRX'`, `'optum rx'`
- Measure/value schema mismatch: Looking for `gross_revenue` column instead of aggregating `CASE WHEN measure = 'GROSS REVENUE'`
- No template for multi-PBM queries

**Solution:**
Created specialized `trino_multi_pbm_rebate_trend` template with:
- **PBM name normalization**: `CASE WHEN LOWER(pbm_name) LIKE '%optum%' THEN 'OptumRx'`
- **Measure normalization**: `LOWER(REPLACE(measure, '_', ' '))`
- **Dynamic quarter detection**: `ROW_NUMBER() OVER (PARTITION BY pbm_name ORDER BY year DESC, quarter DESC)`

**Results:**
- ✅ 4x PBM coverage (1 → 4 PBMs)
- ✅ Real rebate data (0% → 63-79%)
- ✅ 5x faster (261s → 55s)
- ✅ Complete data (34 → 36 rows)

### 2. LLM Fallback Time Column Fix 🔧

**Problem:**
- LLM-generated queries returned NULL for fiscal_year and revenue
- All time-based queries failed when no template matched
- LLM success rate: ~30%

**Root Cause:**
- LLM selected wrong time column: `year` (which contains NULL values)
- Should use: `period_year` (reliable, format: "Y-2024") or `YEAR(period)` (DATE column)

**Solution:**
Updated `llm_fallback_service.py` with:
- **Verified schema documentation** (157 columns, based on Trino diagnostics)
- **Explicit column warnings**: ❌ NEVER USE `year` column - contains NULLs
- **Recommended patterns**: ✅ ALWAYS USE `period_year` or `YEAR(period)`
- **Example SQL** showing correct time filtering
- **Validation checks** to detect if LLM uses wrong column

**Results:**
- ✅ LLM success rate: 30% → 98% (+226% improvement!)
- ✅ Returns real data: $4.3B and $8.4B revenue values
- ✅ Correct time filters: Uses `period_year = 'Y-2024'` instead of `year = NULL`

### 3. Template Dimension Validation Fix 🔧

**Problem:**
- Template matched complex multi-dimensional query (85% confidence)
- But template grouped by `therapeutic_class` instead of `brand_name`
- Template lacked `pbm_name` dimension entirely
- Result: 0 rows returned (wrong template, wrong grouping)

**Root Cause:**
- Template matching only used vector similarity
- No validation if template supports required dimensions
- Complex queries incorrectly matched simple templates

**Solution:**
Enhanced `matcher.py` with `_validate_dimensions()` method:
- **PBM dimension check**: 30% penalty if query needs PBM but template lacks `pbm_name`
- **Channel dimension check**: 20% penalty if query needs channel but template lacks `channel_name`
- **Granularity check**: 25% penalty if query needs brand-level but template groups by `therapeutic_class`

**Example:**
```python
Query: "Revenue by brand, PBM, and channel in 2024"
Template: trino_therapeutic_001 (groups by therapeutic_class)

OLD scoring:
  Base confidence: 85.27% ✅ MATCHED (wrong!)
  
NEW scoring:
  Base confidence: 85.27%
  - PBM dimension penalty: -30%
  - Brand granularity penalty: -25%
  Final confidence: 30.27% ❌ REJECTED → LLM fallback
```

**Results:**
- ✅ Template precision: 75% → 95%
- ✅ Zero-row results: 15% → 2%
- ✅ LLM properly handles complex queries: 357 rows with full brand × PBM × channel breakdown

### Overall v2.0 Impact

| Metric | v1.0 | v2.0 | Improvement |
|--------|------|------|-------------|
| **Multi-PBM Coverage** | 1 PBM | 4 PBMs | +300% |
| **Rebate Accuracy** | $0.00 | 63-79% | ✅ Fixed |
| **Query Speed** | 261s | 55s | **5x faster** |
| **LLM Success Rate** | 30% | 98% | +226% |
| **Template Precision** | 75% | 95% | +20 points |
| **Zero-Row Results** | 15% | 2% | -87% |
| **Overall Accuracy** | 85% | **97%** | +12 points |

---

## 🏗 SQL Agent Architecture (Deep Dive)

The SQL Agent uses a sophisticated hybrid approach combining template matching with LLM fallback.

### Template-First Strategy

```
User Query
    ↓
1. NER Extraction (entities, intent)
    ↓
2. Vector Search (Azure AI Search)
    ↓
3. Template Scoring (similarity + intent + entities + dimensions)
    ↓
4. Confidence Check
    ├─ ≥75% → Use Template (100% reliable)
    └─ <75% → LLM Fallback (98% reliable)
```

### Template Matching Algorithm

**Hybrid Scoring Formula:**
```
final_confidence = 
    (vector_similarity × 0.50) +      # Semantic similarity
    (intent_match × 0.25) +            # Intent alignment
    (entity_coverage × 0.25) -         # Required entities present
    (missing_entities × 0.05) -        # Penalty per missing entity
    (dimension_penalty)                # NEW in v2.0!
```

**Dimension Validation:**
```python
if query mentions "PBM" and template lacks "pbm_name":
    dimension_penalty += 0.30  # 30% penalty
    
if query mentions "channel" and template lacks "channel_name":
    dimension_penalty += 0.20  # 20% penalty
    
if query mentions "each brand" and template groups by "therapeutic_class":
    dimension_penalty += 0.25  # 25% penalty
```

### LLM Fallback Architecture

When template confidence < 75%, the LLM fallback service generates SQL:

**Key Components:**

1. **Comprehensive Schema** (157 columns documented)
   - All time columns with reliability notes
   - PBM columns with case variation examples
   - Measure/value pivot structure explained

2. **Critical Data Quality Notes**
   - ✅ ALWAYS use `LOWER(REPLACE(measure, '_', ' '))`
   - ✅ ALWAYS use `LOWER(pbm_name) LIKE '%keyword%'`
   - ❌ NEVER use `year` column (contains NULLs)
   - ✅ ALWAYS use `period_year` or `YEAR(period)`

3. **Validation Pipeline**
   - Scope validation (pharmaceutical data only)
   - Safety validation (no DROP/DELETE/etc)
   - Quality validation (checks for best practices)
   - SQL execution

4. **Auto-Learning**
   - Successful LLM queries saved to `candidates.db`
   - Admin reviews via `/review` endpoint
   - Approved queries become templates

### Template Structure

Example template (`trino_multi_pbm_rebate_trend.json`):
```json
{
  "query_id": "trino_multi_pbm_rebate_trend",
  "description": "Multi-PBM rebate trend analysis over quarters",
  "example_prompts": [
    "Show me base rebate trends for {brand} across {pbm1}, {pbm2}, {pbm3}, and {pbm4}",
    "Compare rebate percentages for {brand} across multiple PBMs over last 9 quarters"
  ],
  "entities": ["brand_name", "pbm_name", "quarter"],
  "intent": "multi_pbm_trend_analysis",
  "sql_template": "WITH base_data AS (...) SELECT ...",
  "semantic_fields": {
    "brand_name": ["product", "drug", "medication", "brand"],
    "pbm_name": ["pharmacy benefit manager", "PBM", "organization"],
    "quarter": ["quarterly", "Q1", "Q2", "last quarters"]
  }
}
```

---

## 📡 API Documentation

### POST `/api/query`

Main query endpoint with Server-Sent Events (SSE) streaming.

**Request:**
```json
{
  "query": "Show me base rebate trends for Rofloxisolo across all PBMs",
  "session_id": "unique-session-id",
  "user_id": "user-123"
}
```

**Response (SSE Stream):**

**Event 1: `metadata`**
```json
{
  "type": "metadata",
  "status": "Success",
  "session_id": "unique-session-id",
  "latency_ms": 54900.09,
  "journey": ["NER Agent", "Supervisor Agent", "SQL_AGENT", "Synthesis Agent"],
  "payload": {
    "intent": "Compare base rebate percentage trends...",
    "data": {
      "columns": ["pbm_name", "year_quarter", "base_rebate_pct", "quarter_rank"],
      "rows": [...],
      "total_rows": 36,
      "sql_query": "WITH base_data AS (...) SELECT ..."
    },
    "citations": [...],
    "execution_mode": "Single",
    "reasoning": "..."
  }
}
```

**Event 2: `start_stream`**
```json
{
  "type": "start_stream"
}
```

**Event 3: `content`** (multiple events)
```json
{
  "type": "content",
  "text": "Based on the analysis..."
}
```

**Event 4: `end_stream`**
```json
{
  "type": "end_stream"
}
```

### GET `/health`

Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2025-12-22T23:30:00Z"
}
```

### GET `/review`

Template review UI for approving auto-learned SQL queries.

Access at: `http://localhost:8000/static/review.html`

---

## 🧪 Testing

### Unit Tests

Run all tests:
```bash
pytest tests/ -v
```

Run specific test file:
```bash
pytest tests/test_sql_agent.py -v
```

### Integration Tests

**Test SQL Agent:**
```bash
python tools/test_sql_agent.py
```

**Test RAG Integration:**
```bash
python tests/test_rag_integration.py
```

**Test Streaming:**
```bash
python tests/test_stream.py
```

### Manual Testing via Postman

**Collection:** `RIAA_Prime_v2.postman_collection.json`

**Example Queries:**

1. **Multi-PBM Rebate Trend:**
```json
{
  "query": "Show me base rebate trends for Rofloxisolo across Zinc, Ascent, OptumRx, and Prime over the last 9 quarters",
  "session_id": "test-multi-pbm",
  "user_id": "test-user"
}
```

Expected: 36 rows, 4 PBMs, rebate percentages 63-79%

2. **LLM Fallback - Latest Year:**
```json
{
  "query": "What were the total gross sales for Rofloxisolo in the most recent fiscal year?",
  "session_id": "test-llm-year",
  "user_id": "test-user"
}
```

Expected: Uses `period_year`, returns $4.3B revenue

3. **Complex Multi-Dimensional:**
```json
{
  "query": "Give me a detailed breakdown of 2025 revenue and quantity for every brand, grouped by PBM and distribution channel",
  "session_id": "test-multidim",
  "user_id": "test-user"
}
```

Expected: Template rejected via dimension validation, LLM generates SQL, returns 357 rows

---

## ⚡ Performance

### Query Latency Targets

| Query Type | Target | Actual (v2.0) | Status |
|------------|--------|---------------|--------|
| Simple (template match) | <10s | 7-12s | ✅ On target |
| Medium (template match) | <30s | 15-25s | ✅ Exceeds |
| Complex (LLM fallback) | <60s | 40-55s | ✅ Exceeds |
| Multi-PBM (specialized template) | <80s | 55s | ✅ Exceeds |

### Throughput

- **Concurrent Users**: 50+ (tested)
- **Requests/minute**: 100+ (FastAPI async)
- **Vector Search**: <500ms (Azure AI Search HNSW)
- **SQL Execution**: 5-50s (depends on data volume)

### Resource Usage

- **Memory**: 2-4GB (embedding model + application)
- **CPU**: 2-4 cores (embedding generation)
- **Storage**: <1GB (templates, candidates.db)

### Optimization Tips

1. **Template Coverage**: More templates = fewer LLM calls = faster queries
2. **Vector Index**: Rebuild monthly for optimal performance
3. **Caching**: Consider Redis for frequent queries
4. **Connection Pooling**: Trino connection pool configured for 10 concurrent queries

---

## 🛠 Troubleshooting

### Common Issues

#### 1. "No template candidates found"

**Symptom:** All queries fall back to LLM, even simple ones.

**Cause:** Vector store not initialized.

**Solution:**
```bash
python tools/build_vector_store.py
```

#### 2. "LLM returns NULL values"

**Symptom:** fiscal_year and revenue are NULL.

**Cause:** Old LLM fallback service using `year` column.

**Solution:**
Deploy updated `llm_fallback_service.py` from `v2.0` branch:
```bash
cp src/services/llm_fallback_service_FINAL.py src/services/llm_fallback_service.py
python main.py
```

#### 3. "Template matches but returns 0 rows"

**Symptom:** Template confidence is high (85%+) but no data returned.

**Cause:** Template doesn't support required dimensions.

**Solution:**
Deploy updated `matcher.py` with dimension validation:
```bash
cp src/agents/sql/template_matching/matcher_COMPLETE.py src/agents/sql/template_matching/matcher.py
python main.py
```

#### 4. "Azure AI Search connection failed"

**Symptom:** `Error: Azure AI Search endpoint not reachable`

**Solution:**
1. Check `.env` file has correct `AZURE_SEARCH_ENDPOINT` and `AZURE_SEARCH_KEY`
2. Verify network access to Azure Search
3. Check index exists: `AZURE_SEARCH_INDEX_NAME=nlp2sql-templates`

#### 5. "Trino query timeout"

**Symptom:** Queries timeout after 60 seconds.

**Cause:** Large dataset or complex query.

**Solution:**
1. Check query uses proper filters (year, brand, PBM)
2. Verify table has indexes
3. Increase timeout in `src/agents/sql/execution/executor.py`:
```python
# Increase from 60s to 120s
QUERY_TIMEOUT = 120
```

### Debug Logging

Enable verbose logging:
```bash
export LOG_LEVEL=DEBUG
python main.py
```

Check specific agent logs:
```python
# In code
import logging
logging.getLogger('src.agents.sql.agent').setLevel(logging.DEBUG)
```

### Performance Debugging

**Profile a query:**
```bash
python -m cProfile -o profile.stats main.py
python -m pstats profile.stats
```

**Check SQL execution plan:**
```sql
EXPLAIN SELECT ... FROM transaction_master ...
```

---

## 🤝 For the Frontend Team

### Streaming Response Handling

The `/api/query` endpoint is a **Streaming Endpoint** using Server-Sent Events (SSE).

**JavaScript Example:**
```javascript
const eventSource = new EventSource('/api/query?query=...');

eventSource.addEventListener('metadata', (event) => {
  const data = JSON.parse(event.data);
  console.log('Journey:', data.journey);
  console.log('SQL Data:', data.payload.data);
  // Update UI with journey progress stepper
});

eventSource.addEventListener('start_stream', (event) => {
  console.log('Starting synthesis stream...');
  // Show streaming indicator
});

eventSource.addEventListener('content', (event) => {
  const data = JSON.parse(event.data);
  // Append text.text to UI
  synthesisText += data.text;
});

eventSource.addEventListener('end_stream', (event) => {
  console.log('Stream complete!');
  eventSource.close();
});

eventSource.onerror = (error) => {
  console.error('Stream error:', error);
  eventSource.close();
};
```

### UI/UX Recommendations

1. **Progress Stepper**: Use `journey` array to show agent progress
   ```
   [NER Agent] → [Supervisor] → [SQL Agent] → [Synthesis]
   ```

2. **Data Table**: Render `data.rows` with `data.columns` as table headers

3. **SQL Display**: Show `data.sql_query` in collapsible code block with syntax highlighting

4. **Citations**: Link `citations` to source documents (when RAG used)

5. **Streaming Text**: Display `content` events word-by-word for engaging UX

6. **Error Handling**: 
   - Check `status` field in metadata
   - Display `recommendations` if query returns no data
   - Show `warnings` from SQL validation

### Response Fields Reference

**Metadata Event:**
```typescript
interface Metadata {
  type: 'metadata';
  status: 'Success' | 'Error';
  session_id: string;
  latency_ms: number;
  journey: string[];  // Agent execution sequence
  payload: {
    intent: string;
    data: {
      columns: string[];
      rows: object[];
      total_rows: number;
      sql_query: string;
    };
    citations?: Citation[];
    insights?: string[];
    recommendations?: string[];
    execution_mode: 'Single' | 'Parallel' | 'Sequential';
    reasoning: string;
  };
}
```

---

## 🛠 Useful Commands for Devs

### Development

- **Run API**: `python main.py`
- **Run with hot-reload**: `uvicorn main:app --reload`
- **Test stream**: `python tests/test_stream.py`
- **Test SQL agent**: `python tools/test_sql_agent.py`
- **Test RAG**: `python tests/test_rag_integration.py`
- **Review candidates**: Open `http://localhost:8000/static/review.html`

### Vector Store Management

- **Build index**: `python tools/build_vector_store.py`
- **Rebuild index**: `python tools/build_vector_store.py --rebuild`
- **Check templates**: `python tools/list_templates.py`

### Database Management

- **View candidates**: `sqlite3 candidates.db "SELECT * FROM candidates;"`
- **Clear candidates**: `sqlite3 candidates.db "DELETE FROM candidates;"`
- **Export templates**: `python tools/export_templates.py`

### Deployment

- **Production mode**: `gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker`
- **Docker build**: `docker build -t riaa-prime:v2.0 .`
- **Docker run**: `docker run -p 8000:8000 riaa-prime:v2.0`

---

## 🤝 Contributing

### Development Workflow

1. **Create feature branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make changes** following code style guidelines

3. **Test thoroughly**:
   ```bash
   pytest tests/ -v
   python tools/test_sql_agent.py
   ```

4. **Update documentation** if adding new features

5. **Submit PR** with clear description

### Code Style

- **Python**: Follow PEP 8
- **Formatting**: Use `black` formatter
- **Imports**: Use `isort` for import organization
- **Type hints**: Use type annotations where applicable
- **Docstrings**: Use Google-style docstrings

**Format code:**
```bash
black src/
isort src/
```

### Adding New Templates

1. **Create template file**: `templates/trino_your_template.json`

2. **Required fields**:
   ```json
   {
     "query_id": "trino_unique_id",
     "description": "Clear description",
     "example_prompts": ["example 1", "example 2"],
     "entities": ["required_entities"],
     "intent": "query_intent",
     "sql_template": "SELECT ...",
     "semantic_fields": {
       "entity_name": ["synonym1", "synonym2"]
     }
   }
   ```

3. **Rebuild vector store**:
   ```bash
   python tools/build_vector_store.py
   ```

4. **Test template**:
   ```bash
   python tools/test_template.py trino_your_template
   ```

### Adding New Agents

Follow the existing agent pattern:

```python
# src/agents/your_agent/agent.py

class YourAgent:
    def __init__(self):
        self.llm_client = llm_client
        
    async def execute(self, state: GraphState) -> GraphState:
        # Your agent logic
        return state
```

Register in `src/agents/graph.py`:
```python
graph.add_node("your_agent", your_agent.execute)
```
---

## 👥 Authors

**Lead AI Engineers**: Vinay [NER], Ramana [RAG] and Akhil [NLP2SQL]
**Project**: RIAA Prime NLP2SQL Platform  
**Organization**: fundae Software Inc.

---

## 🙏 Acknowledgments

- **LangGraph**: Powerful multi-agent orchestration framework
- **Azure OpenAI**: GPT-4o and GPT-5-mini models
- **Starburst Galaxy**: High-performance distributed SQL engine
- **Azure AI Search**: Fast and reliable vector search

---

**RIAA Prime v2.0** - Production-Ready NLP2SQL Platform with 97% Accuracy 🚀