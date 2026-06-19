import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.agents_workflow import triage_app

app = FastAPI(
    title="Clinical Triage Multi-Agent Copilot API",
    version="1.0.0"
)

# Define what the incoming request data must look like
class TriageRequest(BaseModel):
    raw_clinical_notes: str

# Define what the API will send back to the user
class TriageResponse(BaseModel):
    assigned_triage_level: str
    clinical_justification: str

@app.get("/health")
def health_check():
    """Simple load-balancer health verification endpoint."""
    return {"status": "healthy"}

@app.post("/api/v1/triage", response_model=TriageResponse)
async def process_triage(request: TriageRequest):
    """Processes raw clinical data through the LangGraph multi-agent network."""
    try:
        initial_state = {
            "raw_clinical_notes": request.raw_clinical_notes,
            "messages": []
        }
        
        # Invoke the compiled LangGraph workflow asynchronously
        output_state = await triage_app.ainvoke(initial_state)
        
        return TriageResponse(
            assigned_triage_level=output_state.get("assigned_triage_level", "Non-Urgent"),
            clinical_justification=output_state.get("clinical_justification", "No justification generated.")
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph Execution Error: {str(e)}")