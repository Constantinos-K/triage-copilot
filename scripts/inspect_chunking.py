# scripts/inspect_chunking.py
"""Local-only inspection tool for extract_and_chunk_pdf_pro().

Parses the PDF and prints chunking/header diagnostics WITHOUT calling any
embedding or Supabase API. Safe to run as many times as you want, at no cost -
it never touches embed_and_seed_batch() or main().

Run with: PYTHONPATH=. python scripts/inspect_chunking.py
"""
import os
import re
import pymupdf4llm
from scripts.fetch_merck_manual_data import INPUT_PDF

CACHE_PATH = "/tmp/claude-1000/-home-cubu-Github-linux-triage-copilot/d26c20bb-a718-4232-8a38-633fd6cd3567/scratchpad/merck_manual_md_cache.md"

# --- 0. Parse once, cache to disk (pymupdf4llm parsing is slow on a full textbook) ---
if os.path.exists(CACHE_PATH):
    print(f"Loading cached parsed markdown from {CACHE_PATH}")
    with open(CACHE_PATH, "r", encoding="utf-8") as f:
        md_text = f.read()
else:
    print(f"Parsing {INPUT_PDF} (no cache found, this takes a couple minutes)...")
    md_text = pymupdf4llm.to_markdown(INPUT_PDF)
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(f"Cached parsed markdown to {CACHE_PATH}")

# --- 1. Regex sanity check ---
print("\n=== Regex sanity check ===")
for line in ["## Ischemic Stroke", "### Treatment", "Symptoms include facial droop."]:
    match = re.match(r"^(#{1,3})\s+(.+)", line.strip())
    print(f"  {line!r} -> {'level='+str(len(match.group(1)))+' title='+repr(match.group(2)) if match else 'no match'}")

# --- 2. NEW: header-anchored chunking (mirrors current extract_and_chunk_pdf_pro logic,
#             but operates on the already-parsed/cached md_text to avoid re-parsing) ---
def new_chunking(text, chunk_size_words=250, overlap_words=50):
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
            chunk_words = current_words[i:i + chunk_size_words]
            if not chunk_words:
                break
            chunks.append(prefix + " ".join(chunk_words))
            i += (chunk_size_words - overlap_words)

    for line in text.splitlines():
        header_match = re.match(r"^(#{1,3})\s+(.+)", line.strip())
        if header_match:
            flush_section()
            current_words = []
            level = len(header_match.group(1))
            header_stack = {lvl: t for lvl, t in header_stack.items() if lvl < level}
            header_stack[level] = header_match.group(2).strip()
        else:
            current_words.extend(line.split())
    flush_section()
    return chunks

new_chunks = new_chunking(md_text)
new_words = sum(len(c.split()) for c in new_chunks)

# --- 3. OLD: plain word-count chunking (pre-change logic, for comparison) ---
def old_chunking(text, chunk_size_words=250, overlap_words=50):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size_words]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        i += (chunk_size_words - overlap_words)
    return chunks

old_chunks = old_chunking(md_text)
old_words = sum(len(c.split()) for c in old_chunks)

# --- 4. Report ---
print("\n=== OLD (word-count only) vs NEW (header-anchored) ===")
print(f"OLD: {len(old_chunks)} chunks, {old_words} total words across all chunks")
print(f"NEW: {len(new_chunks)} chunks, {new_words} total words across all chunks")
print(f"Chunk count change: {len(new_chunks) - len(old_chunks):+d} ({(len(new_chunks)/len(old_chunks)-1)*100:+.1f}%)")
print(f"Total word change:  {new_words - old_words:+d} ({(new_words/old_words-1)*100:+.1f}%)")
print(f"Approx token change (x1.3 words->tokens): {(new_words-old_words)*1.3:+.0f} tokens")

# --- 5. Show what real clinical content (not front matter) looks like, further into the book ---
print("\n=== Sample chunks from deeper in the document (index 3000-3002) ===")
for i, chunk in enumerate(new_chunks[3000:3003], 3000):
    print(f"\n--- Chunk {i} ({len(chunk.split())} words) ---")
    print(chunk[:350] + ("..." if len(chunk) > 350 else ""))
