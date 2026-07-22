# triage-copilot

# Project Structure

```text
clinical-triage-agent/
├── .github/
│   └── workflows/
│       └── ci.yml                   # GitHub Actions for automated syntax testing
├── scripts/
│   └── fetch_merck_manual_data.py   # Script to parse and fetch the data from the Merck manual & upload to Supabase
├── src/
│   ├── config.py                    # Loads environment variables (.env) securely
│   ├── main.py                      # FastAPI app entry point and route definitions
│   ├── agents_workflow.py                
│   └── db/                          # Database connection and queries
│       ├── supabase_client.py       # Initializes Supabase connection
│       └── vector_retrieval.py          # Handles pgvector similarity search queries
│   
│
│       
├── val_data/
├── tests/                           # Folder for testing your code
├── .gitignore                       # Tells Git to ignore node_modules, .env, etc.
├── Dockerfile                       # Blueprints for containerizing the FastAPI app
├── README.md                        # Project documentation
├── llm_api_test.py                       
├── run_docker.sh                       
├── supabase_test.py                        
├── test_full_pipeline.py                       
├── test_nodes.py                       
├── test_return_top_3_results.py   
└── requirements.txt                 # Python dependencies

```


Ran once `PYTHONPATH=. python scripts/fetch_merck_manual_data.py` to create the embeddings for the PubMedQA datasets. The 3 top cases that match the user's query will be fetched from the Supabase database.

Folder `src/`