import os
import json
import asyncio
import pandas as pd
from datasets import Dataset
from sklearn.metrics import classification_report
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from langchain_google_genai import ChatGoogleGenerativeAI

from src.agents_workflow import triage_app 
from src.config import Config

# Initialize modern Langfuse client
langfuse = get_client()

def normalize_label(label: str) -> str:
    """Aligns structural agent strings with flat validation dataset keys."""
    if not isinstance(label, str):
        return "Non-Urgent"
    
    label_clean = label.strip()
    
    # Mapping table to bridge variations between dataset and agent nomenclature
    mapping = {
        "Non-Urgent (Low Risk)": "Non-Urgent",
        "Medium Urgency (Medium Risk)": "Medium Urgency",
        "High Urgency (High Risk)": "High Urgency"
    }
    
    if label_clean in mapping:
        return mapping[label_clean]
        
    # Catch-all substring fallback matching
    for key, target in mapping.items():
        if target.lower() in label_clean.lower():
            return target
            
    return label_clean

async def evaluate_pipeline():
    print("📖 Loading expert-vetted validation dataset...")
    with open("val_data/validation_set.json", "r") as f:
        validation_data = json.load(f)[:2] 

    generated_results = []
    print(f"🚀 Pushing {len(validation_data)} cases through LangGraph Multi-Agent network...")
    
    async def process_case(item):
        # Fresh instance per thread prevents async cross-talk race conditions
        item_handler = CallbackHandler()
        
        inputs = {
            "raw_clinical_notes": item["question"],
            "messages": []
        }
        
        config = {"callbacks": [item_handler]}
        outputs = await triage_app.ainvoke(inputs, config=config)
        
        triage_level = outputs.get("assigned_triage_level", "Non-Urgent")
        justification = outputs.get("clinical_justification", "")
        retrieved_docs = [doc.get("long_answer", "") for doc in outputs.get("retrieved_context", [])]
        
        # Track the precise trace identifier for this individual transaction
        trace_id = item_handler.last_trace_id
        
        return {
            "question": item["question"],
            "answer": justification,
            "contexts": retrieved_docs,
            "ground_truth": item["long_answer"],
            "predicted_risk": normalize_label(triage_level),  # Normalize prediction strings
            "expected_risk": normalize_label(item["expected_risk_level"]),  # Normalize target strings
            "trace_id": trace_id
        }

    tasks = [process_case(item) for item in validation_data]
    generated_results = await asyncio.gather(*tasks)

    df = pd.DataFrame(generated_results)
    
    print("\n📊 Calculating Clinical Classification Report...")
    report = classification_report(
        df["expected_risk"].tolist(), 
        df["predicted_risk"].tolist(), 
        zero_division=0
    )
    print(report)
    
    print("\n🧠 Compiling Semantic Ragas Data Structure...")
    ragas_dataset = Dataset.from_pandas(df[["question", "answer", "contexts", "ground_truth"]])
    judge_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", google_api_key=Config.GEMINI_KEY)
    
    print("⚖️ Running LLM-as-a-Judge Ragas Evaluation...")
    scores = evaluate(
        dataset=ragas_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=judge_llm
    )
    
    print("\n🎉 FINAL GLOBAL EVALUATION SCORES:")
    print(scores)

    # Convert evaluation object into a parseable frame to extract row indices
    ragas_output_df = scores.to_pandas()

    print("📤 Pushing row-level analytical metrics to specific Langfuse Traces...")
    for idx, row in ragas_output_df.iterrows():
        target_trace_id = df.loc[idx, "trace_id"]
        
        if not target_trace_id:
            continue
            
        langfuse.create_score(
            trace_id=target_trace_id,
            name="ragas_faithfulness",
            value=float(row["faithfulness"])
        )
        langfuse.create_score(
            trace_id=target_trace_id,
            name="ragas_answer_relevancy",
            value=float(row["answer_relevancy"])
        )
        langfuse.create_score(
            trace_id=target_trace_id,
            name="ragas_context_precision",
            value=float(row["context_precision"])
        )
        
    print("✅ Evaluation metrics successfully published to Langfuse portal.")
    langfuse.flush()

if __name__ == "__main__":
    asyncio.run(evaluate_pipeline())