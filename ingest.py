import os
import glob
from sentence_transformers import SentenceTransformer
import chromadb

# --- Config ---
DOCS_DIR = "../P2E/P2E gming/Campaign"
CHUNK_SIZE = 500        # characters per chunk
CHUNK_OVERLAP = 50      # overlap between chunks to preserve context

# --- Setup ---
client = chromadb.PersistentClient(path=".chromadb")
collection = client.get_or_create_collection("knowledge-base")
model = SentenceTransformer("all-MiniLM-L6-v2")  # small, fast, free


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def ingest_file(filepath: str):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
    embeddings = model.encode(chunks).tolist()

    # Use filename + chunk index as unique IDs
    filename = os.path.basename(filepath)
    ids = [f"{filename}::chunk{i}" for i in range(len(chunks))]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=[{"source": filename, "chunk": i} for i in range(len(chunks))]
    )
    print(f"✓ Ingested {len(chunks)} chunks from {filename}")


if __name__ == "__main__":
    md_files = glob.glob(f"{DOCS_DIR}/**/*.md", recursive=True)
    if not md_files:
        print("No .md files found in data/")
    for fp in md_files:
        ingest_file(fp)
    print("Done. Collection size:", collection.count())