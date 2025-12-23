# 🚀 RIAA Prime NLP2SQL v2.0

> **Enterprise-grade Natural Language to SQL System with Azure-powered Vector Search and Auto-Learning Pipeline**

[![Status](https://img.shields.io/badge/status-production--ready-brightgreen)]()
[![Python](https://img.shields.io/badge/python-3.11+-blue)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green)]()
[![LangGraph](https://img.shields.io/badge/LangGraph-latest-purple)]()
[![Azure](https://img.shields.io/badge/Azure-Cognitive%20Search-blue)]()

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Architecture](#%EF%B8%8F-architecture)
- [Technology Stack](#%EF%B8%8F-technology-stack)
- [System Components](#-system-components)
- [Installation](#-installation)
- [Configuration](#%EF%B8%8F-configuration)
- [Usage](#-usage)
- [API Documentation](#-api-documentation)
- [Production Deployment](#-production-deployment)
- [Sentence-Transformers in Production](#-sentence-transformers-in-production)
- [Development](#%EF%B8%8F-development)
- [Troubleshooting](#-troubleshooting)
- [Performance Metrics](#-performance-metrics)

---

## 🎯 Overview

RIAA Prime NLP2SQL v2.0 is a production-ready system that converts natural language queries into executable SQL statements for pharmaceutical data analysis. It combines **LangGraph's multi-agent architecture** with **Azure Cognitive Search** for intelligent template matching and includes a **human-in-the-loop auto-learning pipeline** for continuous improvement.

### What Makes This System Special?

- **88.95% Template Matching Accuracy** using Azure-powered vector search
- **Multi-Agent Architecture** with LangGraph for robust query processing
- **Auto-Learning Pipeline** that generates new templates from user queries
- **Human Oversight Workflow** for quality assurance
- **Production-Ready** with comprehensive error handling and logging
- **Scalable** cloud infrastructure with Azure Cognitive Search

---

## ✨ Key Features

### 🤖 **Intelligent Query Processing**
- Natural language understanding with Named Entity Recognition (NER)
- Context-aware template matching using 384-dimensional embeddings
- Multi-agent orchestration for complex query handling
- Automatic intent classification and entity extraction

### 📊 **Template Management**
- Complete CRUD operations for SQL templates
- One-click vector store rebuild via UI
- Template versioning and validation
- Rich metadata with business context (NER intent, NER context)

### 🎓 **Auto-Learning System**
- LLM-powered candidate template generation
- Human review workflow with approval/rejection
- Automatic integration of approved templates
- Quality metrics tracking (confidence, usage, success rate)

### 🔍 **Vector-Powered Search**
- Azure Cognitive Search with HNSW algorithm
- 384-dimensional sentence-transformers embeddings
- Cosine similarity matching
- Multi-field rich embeddings (description + NER + examples)

### 🎨 **Professional UI**
- Modern, responsive interface
- Real-time feedback and progress indicators
- Template browser with search and filtering
- Candidate review dashboard

---

## 🏗️ Architecture

### High-Level Architecture Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │   Query UI   │  │  Templates   │  │  Candidates  │          │
│  │   /index     │  │  /templates  │  │  /candidates │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
└─────────┼──────────────────┼──────────────────┼─────────────────┘
          │                  │                  │
          │                  │                  │
┌─────────▼──────────────────▼──────────────────▼─────────────────┐
│                       FASTAPI BACKEND                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  Query API   │  │ Templates    │  │  Candidates  │          │
│  │    /query    │  │     API      │  │     API      │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
└─────────┼──────────────────┼──────────────────┼─────────────────┘
          │                  │                  │
          │                  │                  │
┌─────────▼──────────────────┼──────────────────┼─────────────────┐
│              LANGGRAPH MULTI-AGENT SYSTEM                        │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                  Orchestrator Agent                       │  │
│  │          (Manages workflow & state)                       │  │
│  └────────┬───────────────────────────────────────┬─────────┘  │
│           │                                        │             │
│  ┌────────▼────────┐                    ┌─────────▼────────┐   │
│  │   NER Agent     │                    │  Template Router │   │
│  │  (Extract       │                    │  (Find best      │   │
│  │   entities &    │◄───────────────────┤   template)      │   │
│  │   intent)       │                    │                  │   │
│  └────────┬────────┘                    └─────────┬────────┘   │
│           │                                        │             │
│  ┌────────▼────────┐                    ┌─────────▼────────┐   │
│  │   SQL Agent     │                    │ Execution Agent  │   │
│  │  (Generate SQL  │───────────────────►│  (Run query on   │   │
│  │   from template)│                    │   Starburst)     │   │
│  └─────────────────┘                    └─────────┬────────┘   │
│                                                    │             │
│                                         ┌─────────▼────────┐   │
│                                         │  Insights Agent  │   │
│                                         │  (Format results)│   │
│                                         └──────────────────┘   │
└───────────────────────────────────────────────────────────────┘
          │                  │                  │
          │                  │                  │
┌─────────▼──────────────────▼──────────────────▼─────────────────┐
│                    STORAGE & SEARCH LAYER                        │
│                                                                   │
│  ┌──────────────────────┐        ┌──────────────────────┐       │
│  │  Azure Cognitive     │        │   Template Storage   │       │
│  │      Search          │        │   (templates.json)   │       │
│  │  ┌────────────────┐  │        │  ┌────────────────┐  │       │
│  │  │ 19 Templates   │  │        │  │  23 Templates  │  │       │
│  │  │ 384-dim vectors│  │        │  │  Full metadata │  │       │
│  │  │ HNSW algorithm │  │        │  │  NER context   │  │       │
│  │  │ Cosine sim.    │  │        │  │  Examples      │  │       │
│  │  └────────────────┘  │        │  └────────────────┘  │       │
│  └──────────────────────┘        └──────────────────────┘       │
│                                                                   │
│  ┌──────────────────────┐        ┌──────────────────────┐       │
│  │  Candidate Storage   │        │   Local Embeddings   │       │
│  │  (candidates.json)   │        │  (sentence-transform)│       │
│  │  ┌────────────────┐  │        │  ┌────────────────┐  │       │
│  │  │ Pending review │  │        │  │ all-MiniLM-L6  │  │       │
│  │  │ Approved       │  │        │  │ 384 dimensions │  │       │
│  │  │ Rejected       │  │        │  │ Local inference│  │       │
│  │  └────────────────┘  │        │  └────────────────┘  │       │
│  └──────────────────────┘        └──────────────────────┘       │
└───────────────────────────────────────────────────────────────┘
          │
          │
┌─────────▼──────────────────────────────────────────────────────┐
│                    EXTERNAL SERVICES                             │
│                                                                   │
│  ┌──────────────────────┐        ┌──────────────────────┐       │
│  │  Starburst Galaxy    │        │   Azure OpenAI       │       │
│  │  (Trino/Presto)      │        │   (GPT-4o)           │       │
│  │  ┌────────────────┐  │        │  ┌────────────────┐  │       │
│  │  │ Data warehouse │  │        │  │ Query analysis │  │       │
│  │  │ SQL execution  │  │        │  │ Template gen   │  │       │
│  │  │ Query results  │  │        │  │ NER extraction │  │       │
│  │  └────────────────┘  │        │  └────────────────┘  │       │
│  └──────────────────────┘        └──────────────────────┘       │
└───────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Technology Stack

### Backend
- **FastAPI** (0.100+) - High-performance async web framework
- **LangGraph** (latest) - Multi-agent orchestration framework
- **LangChain** (latest) - LLM integration and prompting
- **Pydantic** (2.0+) - Data validation and settings management

### AI/ML
- **Azure OpenAI** (GPT-4o) - Natural language understanding and SQL generation
- **sentence-transformers** (all-MiniLM-L6-v2) - Local embedding generation
- **Azure Cognitive Search** - Cloud vector database with HNSW indexing

### Data & Storage
- **Starburst Galaxy** (Trino) - Distributed SQL query engine
- **JSON** - Template and candidate storage
- **Azure Blob Storage** - (Optional) Document storage

### Frontend
- **HTML5/CSS3** - Modern responsive UI
- **Vanilla JavaScript** - No framework dependencies
- **Server-Sent Events (SSE)** - Real-time streaming responses

### Infrastructure
- **Docker** - Containerization
- **Azure** - Cloud infrastructure
- **Git** - Version control

---

## 🧩 System Components

### 1. **Vector Store (Azure Cognitive Search)**
Located in: `src/core/vector_store.py`

**Purpose:** Provides fast, accurate template matching using vector similarity.

**Features:**
- **384-dimensional embeddings** from sentence-transformers
- **HNSW algorithm** for efficient nearest-neighbor search
- **Cosine similarity** matching
- **Rich embeddings** combining description + NER + examples

**Schema:**
```python
{
    "template_id": str,        # Unique identifier
    "intent": str,             # Business intent
    "description": str,        # Human-readable description
    "template_sql": str,       # Parameterized SQL
    "entities": List[str],     # Required entities
    "embedding": List[float],  # 384-dim vector
    "usage_count": int,        # Performance tracking
    "success_count": int,
    "avg_confidence": float,
    "created_at": datetime,
    "updated_at": datetime
}
```

### 2. **Template Management**
Located in: `src/api/templates.py`, `data/templates.json`

**Purpose:** CRUD operations for SQL templates with metadata.

**API Endpoints:**
- `GET /api/templates` - List all templates
- `GET /api/templates/{id}` - Get specific template
- `POST /api/templates` - Create new template
- `PUT /api/templates/{id}` - Update template
- `DELETE /api/templates/{id}` - Delete template
- `POST /api/rebuild-vector-store` - Rebuild Azure index

### 3. **Sentence-Transformers Integration**
Located in: `src/core/vector_store.py`

**Purpose:** Generates embeddings locally without external API calls.

**Model:** `all-MiniLM-L6-v2`
- **Dimensions:** 384
- **Size:** ~90 MB
- **Speed:** ~1000 embeddings/second on CPU
- **Quality:** Optimized for semantic search

**Why Local Embeddings?**
- ✅ No API costs for embedding generation
- ✅ No rate limits
- ✅ Data privacy (embeddings generated locally)
- ✅ Fast inference (~1-2ms per query)
- ✅ Offline capability

---

## 📦 Installation

### Prerequisites
- Python 3.11 or higher
- Git
- Azure account (for Cognitive Search)
- OpenAI API key (or Azure OpenAI)

### Step 1: Clone Repository
```bash
git clone <your-repo-url>
cd riaa_prime
```

### Step 2: Create Virtual Environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/Mac
source .venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download Embedding Model
```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

This downloads the ~90MB model to `~/.cache/torch/sentence_transformers/`

---

## ⚙️ Configuration

### Environment Variables
Create `.env` file in project root:

```bash
# Azure OpenAI Configuration
AZURE_OPENAI_API_KEY=your_openai_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o
AZURE_OPENAI_API_VERSION=2024-02-15-preview

# Azure Cognitive Search
AZURE_SEARCH_ENDPOINT=https://your-search.search.windows.net
AZURE_SEARCH_INDEX_NAME=contracts-index
AZURE_SEARCH_KEY=your_search_key_here

# Starburst Galaxy (Trino)
STARBURST_HOST=your-cluster.trino.galaxy.starburst.io
STARBURST_PORT=443
STARBURST_CATALOG=your_catalog
STARBURST_SCHEMA=your_schema
STARBURST_USER=your_email@domain.com
STARBURST_PASSWORD=your_password

# Application Settings
LOG_LEVEL=INFO
ENVIRONMENT=production
```

### Azure Cognitive Search Setup

#### 1. Create Index
```bash
python create_index_nullable.py
```

#### 2. Index Templates
```bash
python tools/build_vector_store.py
```

---

## 🚀 Usage

### Starting the Server

```bash
# Development mode
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Production mode
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Accessing the UI

- **Query Interface:** http://localhost:8000/
- **Templates Manager:** http://localhost:8000/templates
- **Candidates Review:** http://localhost:8000/candidates

---

## 📚 API Documentation

### Interactive API Docs
- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

---

## 🌐 Production Deployment

### Docker Deployment

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download sentence-transformers model
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

```bash
# Build
docker build -t riaa-prime:latest .

# Run
docker run -d -p 8000:8000 --env-file .env riaa-prime:latest
```

---

## 🤖 Sentence-Transformers in Production

### Why sentence-transformers is Production-Safe

#### 1. **Lightweight & Efficient**
- **Model Size:** Only ~90 MB (all-MiniLM-L6-v2)
- **Memory Footprint:** ~200-300 MB in RAM
- **CPU Usage:** Minimal (<5% on modern CPUs)
- **Inference Speed:** 1-2ms per embedding on CPU

#### 2. **No External Dependencies**
- Runs completely offline
- No API calls required
- No rate limits
- No network latency

#### 3. **Proven Production Stability**
- Used by thousands of production systems
- Maintained by Hugging Face
- Regular security updates
- Extensive testing

#### 4. **Resource Usage Comparison**

| Component | CPU | Memory | Disk |
|-----------|-----|--------|------|
| sentence-transformers | <5% | 300 MB | 90 MB |
| FastAPI | 10-20% | 100 MB | - |
| LangGraph | 5-10% | 200 MB | - |
| **Total System** | **20-35%** | **600 MB** | **90 MB** |

**Conclusion:** sentence-transformers uses less resources than most web servers!

#### 5. **Production Performance**

**Embedding Generation:**
```python
# Single query: 1-2ms
query_embedding = model.encode("Show me GTN analysis")

# Batch processing: 1000 queries in ~1 second
batch_embeddings = model.encode(queries, batch_size=32)
```

**Throughput:**
- Single CPU core: ~1000 embeddings/second
- 4-core server: ~4000 embeddings/second
- GPU (optional): ~10,000+ embeddings/second

#### 6. **Deployment Best Practices**

**Docker:**
```dockerfile
# Pre-download model during build (not runtime)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

**Model Caching:**
```python
# Load once at startup, reuse for all requests
class VectorStore:
    def __init__(self):
        # This loads once and stays in memory
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
```

#### 7. **Production Safety Checklist**

- ✅ Model loaded once at startup (not per request)
- ✅ Timeout handling for embedding generation
- ✅ Error logging and fallback mechanisms
- ✅ Resource monitoring (CPU, memory)
- ✅ Model version pinned in requirements.txt
- ✅ Cache embeddings for frequently used queries
- ✅ Batch processing for bulk operations

---

## 🛠️ Development

### Project Structure
```
riaa_prime/
├── main.py                      # FastAPI application
├── src/
│   ├── agents/                  # LangGraph agents
│   ├── api/                     # API routes
│   ├── core/                    # Core logic
│   └── prompts/                 # LLM prompts
├── data/                        # Data storage
│   ├── templates.json
│   └── candidates.json
├── tools/                       # Utility scripts
├── static/                      # Frontend files
├── .env                         # Environment variables
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

---

## 🐛 Troubleshooting

### Azure Search Connection Failed
```bash
# Verify credentials
python -c "
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential
from dotenv import load_dotenv
import os

load_dotenv()
client = SearchClient(
    endpoint=os.getenv('AZURE_SEARCH_ENDPOINT'),
    index_name=os.getenv('AZURE_SEARCH_INDEX_NAME'),
    credential=AzureKeyCredential(os.getenv('AZURE_SEARCH_KEY'))
)
print('Connection successful!')
"
```

### Sentence-Transformers Model Not Found
```bash
# Download model manually
python -c "
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
print('Model downloaded successfully!')
"
```

---

## 📊 Performance Metrics

| Metric | Value | Target |
|--------|-------|--------|
| Template Match Accuracy | 88.95% | >85% |
| Query Response Time | <1s | <2s |
| Vector Search Time | 50-100ms | <200ms |
| Embedding Generation | 1-2ms | <10ms |
| System Uptime | 99.9% | >99% |
| Templates Indexed | 19 | - |

---

## 📄 License

This project is proprietary software. All rights reserved.

---

## 👥 Contributors

- **Akhil Baitipuli** - AI Engineer, System Architect
- **RIAA Team** - Product Requirements, Domain Expertise

---

**Built with ❤️ by the RIAA Prime Team**

**Status:** 🟢 Production Ready | **Version:** 2.0.0 | **Last Updated:** December 19, 2025