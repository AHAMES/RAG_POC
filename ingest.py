import os
import glob
import json
import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from crawler import fetch_urls_from_text


load_dotenv()
ingest_dir = os.getenv("INGEST_DIR")

#  Config
DOCS_DIR = f"{ingest_dir}"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

#  Setup
client = chromadb.PersistentClient(path=".chromadb")
collection = client.get_or_create_collection("knowledge-base")
model = SentenceTransformer("all-MiniLM-L6-v2")


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return [c for c in chunks if c.strip()]  # drop empty chunks


def store_chunks(chunks: list[str], filename: str):
    if not chunks:
        print(f"  ⚠ No content extracted from {filename}, skipping.")
        return

    # Prepend filename to each chunk before embedding
    # Strip extension and replace hyphens/underscores for readability
    label = os.path.splitext(filename)[0].replace("-", " ").replace("_", " ")
    enriched = [f"[Document: {label}]\n{chunk}" for chunk in chunks]

    embeddings = model.encode(enriched).tolist()
    ids = [f"{filename}::chunk{i}" for i in range(len(chunks))]
    collection.upsert(
        ids=ids,
        documents=enriched,   # store enriched version
        embeddings=embeddings,
        metadatas=[{"source": filename, "chunk": i} for i in range(len(chunks))]
    )
    print(f"  ✓ {len(chunks)} chunks from {filename}")


def ingest_markdown(filepath: str):
    """Ingests markdown files from a filepath"""
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    # Crawl any URLs found and append their content at the end for additional context
    crawled = fetch_urls_from_text(text)
    if crawled:
        text = text + "\n\n" + crawled

    chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
    store_chunks(chunks, os.path.basename(filepath))

def ingest_pdf(filepath: str):
    """Ingests pdf files from a filepath"""
    reader = PdfReader(filepath)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    full_text = "\n\n".join(pages)
    chunks = chunk_text(full_text, CHUNK_SIZE, CHUNK_OVERLAP)
    store_chunks(chunks, os.path.basename(filepath))


def ingest_canvas(filepath: str):
    """Ingests .Canvas (json) files from a filepath"""
    with open(filepath, "r", encoding="utf-8") as f:
        canvas = json.load(f)

    # Extract only text nodes — file/link/group nodes don't carry direct content
    text_nodes = [
        node["text"]
        for node in canvas.get("nodes", [])
        if node.get("type") == "text" and node.get("text", "").strip()
    ]

    if not text_nodes:
        print(f"  ⚠ No text nodes found in {os.path.basename(filepath)}, skipping.")
        return

    # Each node is chunked independently to preserve its context
    filename = os.path.basename(filepath)
    all_chunks = []
    for node_idx, node_text in enumerate(text_nodes):
        node_chunks = chunk_text(node_text, CHUNK_SIZE, CHUNK_OVERLAP)
        # Prefix node index into ID to avoid collisions across nodes
        for chunk_idx, chunk in enumerate(node_chunks):
            all_chunks.append((f"{filename}::node{node_idx}::chunk{chunk_idx}", chunk))

    if not all_chunks:
        return

    ids = [c[0] for c in all_chunks]
    texts = [c[1] for c in all_chunks]
    embeddings = model.encode(texts).tolist()
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"source": filename, "chunk": i} for i in range(len(texts))]
    )
    print(f"  ✓ {len(texts)} chunks from {len(text_nodes)} canvas nodes in {filename}")


if __name__ == "__main__":
    md_files = glob.glob(f"{DOCS_DIR}/**/*.md", recursive=True)
    pdf_files = glob.glob(f"{DOCS_DIR}/**/*.pdf", recursive=True)
    canvas_files = glob.glob(f"{DOCS_DIR}/**/*.canvas", recursive=True)

    print(f"Found: {len(md_files)} markdown, {len(pdf_files)} PDF, {len(canvas_files)} canvas\n")

    for fp in md_files:
        ingest_markdown(fp)
    for fp in pdf_files:
        ingest_pdf(fp)
    for fp in canvas_files:
        ingest_canvas(fp)

    print(f"\nDone. Total chunks in collection: {collection.count()}")