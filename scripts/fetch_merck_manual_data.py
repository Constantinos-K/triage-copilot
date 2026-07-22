# scripts/fetch_merck_manual_data.py
import os
import re
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
import pymupdf4llm
from google import genai
from src.db.supabase_client import supabase
from src.config import Config

# Run with: PYTHONPATH=. python scripts/fetch_merck_manual_data.py
# The validation_set.json file contains case studies artificially produced using an LLM

INPUT_PDF = "Merck_Manual_19th_ed.pdf"

CONCURRENT_WORKERS = 4
BATCH_SIZE = 25
MAX_RETRIES = 5


def execute_with_retry(func, *args, **kwargs):
    for attempt in range(MAX_RETRIES):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            err_msg = str(e)
            is_transient = any(x in err_msg for x in ["429", "RESOURCE_EXHAUSTED", "timeout", "disconnected", "57014"])
            
            if is_transient and attempt < MAX_RETRIES - 1:
                sleep_time = (2 ** attempt) + random.uniform(0.5, 1.5)
                print(f"Action failed due to rate-limit/timeout. Retrying in {sleep_time:.2f}s... (Attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(sleep_time)
            else:
                raise e


def extract_and_chunk_pdf_pro(pdf_path: str, chunk_size_words: int = 250, overlap_words: int = 50) -> list:
    """Extracts text while respecting column layouts and tables via PyMuPDF4LLM.

    Chunks are split on the manual's own markdown headers (#, ##, ###) rather than
    a raw word count, and each chunk is prefixed with its full header breadcrumb
    (e.g. "Stroke > Ischemic Stroke > Treatment"). This keeps a chunk's embedding
    anchored to its clinical topic even when the chunk itself is dosing/treatment
    text that doesn't share vocabulary with the disease's symptom description.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Target PDF not found: {pdf_path}")

    print(f"Executing layout-aware markdown parsing on: {pdf_path}...")
    md_text = pymupdf4llm.to_markdown(pdf_path)

    chunks = []
    header_stack = {}
    current_words = []

    def breadcrumb():
        return " > ".join(header_stack[level] for level in sorted(header_stack)) or "General"

    def flush_section():
        if not current_words:
            return
        prefix = f"Section: {breadcrumb()}\n\n"
        i = 0
        while i < len(current_words):
            chunk_words = current_words[i : i + chunk_size_words]
            if not chunk_words:
                break
            chunks.append(prefix + " ".join(chunk_words))
            i += (chunk_size_words - overlap_words)

    for line in md_text.splitlines():
        header_match = re.match(r"^(#{1,3})\s+(.+)", line.strip())
        if header_match:
            flush_section()
            current_words = []
            level = len(header_match.group(1))
            # Drop stale sub-headers once we move to a new section at this level or shallower
            header_stack = {lvl: title for lvl, title in header_stack.items() if lvl < level}
            header_stack[level] = header_match.group(2).strip()
        else:
            current_words.extend(line.split())
    flush_section()

    print(f"Packed {len(chunks)} header-anchored medical text chunks.")
    return chunks


def embed_and_seed_batch(client: genai.Client, batch_contents: list):
    """Worker task that handles embedding creation and uploads safely to Supabase."""
    def _fetch_embeddings():
        return client.models.embed_content(
            model="gemini-embedding-001", 
            contents=batch_contents
        )
    
    try:
        embedding_response = execute_with_retry(_fetch_embeddings)
    except Exception as e:
        print(f"Embedding API call aborted after max retries: {str(e)}")
        return

    bulk_insert_data = []
    for chunk_text, embedding_obj in zip(batch_contents, embedding_response.embeddings):
        summary_header = " ".join(chunk_text.split()[:12]) + "..."
        bulk_insert_data.append({
            "question": summary_header, 
            "long_answer": chunk_text,   
            "category": "merck_manual_protocol",
            "embedding": embedding_obj.values
        })
        
    def _write_to_db():
        supabase.table("knowledge_base").insert(bulk_insert_data).execute()

    try:
        execute_with_retry(_write_to_db)
    except Exception as e:
        print(f" Supabase database write aborted after max retries: {str(e)}")


def main():
    client = genai.Client(api_key=Config.GEMINI_KEY)
    all_chunks = extract_and_chunk_pdf_pro(INPUT_PDF)

    print(f"\nLaunching throttled pipeline with {CONCURRENT_WORKERS} concurrent workers...")

    batches = [all_chunks[x:x+BATCH_SIZE] for x in range(0, len(all_chunks), BATCH_SIZE)]
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
        futures = {executor.submit(embed_and_seed_batch, client, batch): batch for batch in batches}
        completed_count = 0
        for future in as_completed(futures):
            completed_count += 1
            if completed_count % 5 == 0 or completed_count == len(batches):
                print(f"Progress: {completed_count}/{len(batches)} batches processed.")

    elapsed_time = time.time() - start_time
    print(f"\nPipeline complete! Ingested everything in {elapsed_time:.2f} seconds (~{elapsed_time/60:.1f} minutes).")


if __name__ == "__main__":
    main()