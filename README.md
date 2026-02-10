# 🇮🇳 Local Multilingual Legal AI System (India)

**Privacy-First • CPU-Only • Grounded Legal RAG**

---

> A fully local, legally grounded, multilingual Legal AI system designed for the Indian judicial ecosystem. This system assists licensed advocates and legal researchers by providing accurate, cited answers based on ingested legal documents.

## Features

*   **Intelligent Search**:
    *   **Query Expansion**: Automatically expands user queries with legal synonyms and related terms (e.g., "defense of family" becomes "right of private defence") to ensure relevant documents are found.
    *   **Hybrid Search**: Combines traditional keyword search (BM25) with modern semantic vector search, using a sophisticated ranking algorithm (Reciprocal Rank Fusion) to deliver highly accurate and relevant results.
*   **Grounded & Citable Answers**: The RAG pipeline generates answers based *only* on the provided documents and provides detailed citations for every claim, allowing for easy verification.
*   **Automatic & Efficient Ingestion**:
    *   On first run, the system automatically ingests and indexes all documents from the `backend/data` directory.
    *   On subsequent startups, it intelligently checks for new or modified files and only processes those, ensuring fast startup times.
*   **Privacy by Design**: Everything runs locally—from the language model to the vector database. No data ever leaves your machine.
*   **Optimized for CPU**: Designed to run efficiently on modern consumer-grade CPUs without requiring a dedicated GPU.

---

## Getting Started

### Prerequisites

*   **Python 3.11+**
*   **Node.js and npm** (for the UI)
*   **Ollama**: Ensure Ollama is installed and running. You need to have a model available. The default model for this project is `qwen3:4b-instruct-2507-q4_K_M`.
    ```bash
    ollama pull qwen3:4b-instruct-2507-q4_K_M
    ```
*   **Qdrant**: The vector database. The easiest way to run it is with Docker:
    ```bash
    docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
    ```

### 1. Setup the Backend

First, set up and run the Python backend.

```bash
# 1. Clone the repository (if you haven't already)
git clone <repository-url>
cd <repository-name>

# 2. Create and activate a Python virtual environment
python -m venv env
# On Windows
.\env\Scripts\activate
# On macOS/Linux
source env/bin/activate

# 3. Install the required Python packages
pip install -r backend/requirements.txt
```

### 2. Add Legal Documents

Place your legal documents (PDFs) into the relevant subdirectories within the `backend/data/` folder. The folder structure determines how the documents are categorized.

```
backend/data/
├── acts/
│   └── THE BHARATIYA NYAYA SANHITA, 2023.pdf
├── constitution/
│   └── The Constitution of India.pdf
└── judgments/
    └── a_sample_judgment.pdf
```

### 3. Run the Backend Server

Execute the `run_cpu.bat` script (or the equivalent commands on your OS) to start the server.

```bash
# On Windows
run_cpu.bat
```

**IMPORTANT**: The **first time** you start the server, it will begin ingesting all the documents you added. This is a one-time process that can be very time-consuming (15-30+ minutes depending on your CPU and the number of documents). You will see detailed logs in the console. Please wait for this process to complete.

Subsequent server startups will be much faster, as the system will only ingest new or modified documents.

### 4. Run the Frontend

To interact with the Legal AI, run the web-based user interface.

```bash
# 1. Navigate to the UI directory
cd ui

# 2. Install Node.js dependencies
npm install

# 3. Start the development server
npm run dev
```

You can now access the application in your browser, usually at **http://localhost:5173**.

---

## Technology Stack

| Layer       | Technology                               | Rationale                                   |
| ----------- | ---------------------------------------- | ------------------------------------------- |
| API         | FastAPI                                  | Async, fast, and production-ready.          |
| Workflow    | LangGraph                                | For building deterministic, stateful graphs.|
| LLM Runtime | Ollama                                   | Runs LLMs locally and quantized.            |
| Embeddings  | `sentence-transformers/all-MiniLM-L6-v2` | CPU-efficient and effective for semantics.  |
| Vector DB   | Qdrant (local)                           | Disk-based storage for low RAM usage.       |
| Frontend    | React (TypeScript) + Vite                | Modern, fast, and robust UI development.    |

---

## Legal RAG Architecture

This system uses a sophisticated, multi-stage RAG pipeline to ensure high-quality, grounded answers.

**1. Query Expansion**
The user's initial query is passed to an LLM, which expands it with relevant legal synonyms and concepts. This ensures that documents using different terminology (e.g., "right of private defence" vs. "self-defense") are not missed.

**2. Hybrid Retrieval (RRF)**
The expanded query is used to perform two types of searches in parallel:
*   **Vector Search**: A semantic search that looks for conceptual similarity.
*   **Keyword Search (BM25)**: A traditional full-text search.

The results from both searches are intelligently combined and re-ranked using **Reciprocal Rank Fusion (RRF)** to produce a final, highly relevant list of document chunks.

**3. Synthesis**
The top-ranked document chunks are provided to the final LLM along with the original user query. The model's task is to synthesize a comprehensive answer based *only* on the provided context and to generate detailed citations for each piece of information used.

**4. Grounding & Citation Enforcement**
The entire process is designed to prevent hallucinations. The final LLM is strictly instructed not to use outside knowledge. If the retrieved documents do not contain the answer, the system will state that, rather than inventing an answer.

---

## Legal Disclaimer

This system is an assistive legal research and drafting tool. It is not a replacement for professional legal judgment. Final responsibility for any legal opinion, court filing, or advice rests with licensed legal professionals.