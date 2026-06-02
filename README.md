# triage-copilot

# Project Structure

```text
clinical-triage-agent/
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions for automated syntax testing
├── scripts/
│   └── fetch_pubmed_qa_data.py   # Script to fetch PubMedQA & upload to Supabase
├── src/
│   ├── __init__.py
│   ├── config.py                # Loads environment variables (.env) securely
│   ├── main.py                  # FastAPI app entry point and route definitions
│   ├── agents/                  # Core LangGraph implementation
│   │   ├── __init__.py
│   │   ├── state.py             # Pydantic state definition shared by all nodes
│   │   ├── graph.py             # Compiles the LangGraph workflow/edges
│   │   ├── nodes.py             # Code for Agent 1, Similarity, Agent 2, & Critic
│   │   └── conditional_edges.py # Routing logic for the Critic's repair loop
│   ├── db/                      # Database connection and queries
│   │   ├── __init__.py
│   │   ├── supabase_client.py   # Initializes Supabase connection
│   │   └── vector_store.py      # Handles pgvector similarity search queries
│   └── schemas/                 # API Validation Layers
│       ├── __init__.py
│       └── api_models.py        # Input/Output Pydantic structures for FastAPI
├── tests/                       # Folder for testing your code
├── .env.example                 # Template showing required API keys (no secrets!)
├── .gitignore                   # Tells Git to ignore node_modules, .env, etc.
├── Dockerfile                   # Blueprints for containerizing the FastAPI app
├── README.md                    # Project documentation
└── requirements.txt             # Python dependencies
```

The PubMedQA data are fetched from the `datasets` packages that provides datasets from HuggingFace. Data loading occurs
in `fetch_pubmed_qa_data.py`.

Ran once `PYTHONPATH=. python scripts/fetch_pubmed_qa_data.py` to create the embeddings for the PubMedQA datasets. The 3 top cases that match the user's query will be fetched from the Supabase database.

Folder `src/`