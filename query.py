import os
import re
import chromadb
import numpy as np
from groq import Groq
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv

load_dotenv()

# --- Config ---
TOP_K = 5
FINAL_K = 3
RRF_K = 60
MODEL = "llama-3.3-70b-versatile"  # best free model on Groq

AGGREGATE_TRIGGERS = [
    "who are", "list", "all the", "every", "members",
    "roster", "what are all", "give me all",
    "enumerate", "full list", "everyone"
]

# --- Setup ---
chroma_client = chromadb.PersistentClient(path=".chromadb")
collection = chroma_client.get_or_create_collection("knowledge-base")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
llm = Groq(api_key=os.getenv("GROQ_API_KEY"))




# --- Retrieval ---

def load_all_chunks() -> list[dict]:
    results = collection.get(include=["documents", "metadatas"])
    return [
        {"id": id_, "text": doc, "source": meta["source"]}
        for id_, doc, meta in zip(
            results["ids"],
            results["documents"],
            results["metadatas"]
        )
    ]


def retrieve_semantic(question: str, n: int) -> list[dict]:
    embedding = embed_model.encode(question).tolist()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=n,
        include=["documents", "metadatas", "distances"]
    )
    return [
        {"id": id_, "text": doc, "source": meta["source"], "score": dist}
        for id_, doc, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )
    ]


def retrieve_bm25(question: str, chunks: list[dict], n: int) -> list[dict]:
    tokenized_corpus = [c["text"].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(question.lower().split())
    scored = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    return [
        {"id": c["id"], "text": c["text"], "source": c["source"], "score": s}
        for c, s in scored[:n]
    ]


def reciprocal_rank_fusion(semantic_hits: list[dict], bm25_hits: list[dict], k: int = RRF_K) -> list[dict]:
    scores = {}
    for rank, hit in enumerate(semantic_hits):
        id_ = hit["id"]
        scores[id_] = scores.get(id_, {"hit": hit, "score": 0})
        scores[id_]["score"] += 1 / (k + rank + 1)
    for rank, hit in enumerate(bm25_hits):
        id_ = hit["id"]
        scores[id_] = scores.get(id_, {"hit": hit, "score": 0})
        scores[id_]["score"] += 1 / (k + rank + 1)
    ranked = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
    return [r["hit"] for r in ranked]


def identify_target_document(question: str, all_chunks: list[dict]) -> str | None:
    """
    For aggregate queries, find which document the question is about
    by running a quick hybrid search and taking the top result's source.
    """
    semantic_hits = retrieve_semantic(question, TOP_K)
    bm25_hits = retrieve_bm25(question, all_chunks, TOP_K)
    fused = reciprocal_rank_fusion(semantic_hits, bm25_hits)
    return fused[0]["source"] if fused else None


def retrieve_full_document(
    source: str,
    all_chunks: list[dict],
    question: str = None,
    window: int = 50
) -> list[dict]:
    """
    Return chunks from a source file.
    If the document has more than `window` chunks and a question is provided,
    anchor the window to the most relevant chunk and return up to `window` chunks from there.
    """
    doc_chunks = [c for c in all_chunks if c["source"] == source]

    if len(doc_chunks) <= window or question is None:
        return doc_chunks

    # Find the most relevant chunk within this document using semantic search
    doc_texts = [c["text"] for c in doc_chunks]
    query_embedding = embed_model.encode(question).tolist()
    doc_embeddings = embed_model.encode(doc_texts).tolist()

    # Cosine similarity between query and each chunk
    import numpy as np
    q = np.array(query_embedding)
    scores = [
        float(np.dot(q, np.array(e)) / (np.linalg.norm(q) * np.linalg.norm(e) + 1e-10))
        for e in doc_embeddings
    ]

    anchor_idx = int(np.argmax(scores))
    start = max(0, anchor_idx - 5)          # 5 chunks before the anchor for context
    end = min(len(doc_chunks), start + window)
    start = max(0, end - window)            # adjust start if end hit the boundary

    print(f"  📖 Large document ({len(doc_chunks)} chunks) — windowing [{start}:{end}] anchored at chunk {anchor_idx}")
    return doc_chunks[start:end]

def retrieve_combined(question: str, all_chunks: list[dict]) -> list[dict]:
    """
    For aggregate queries:
    1. Pull all chunks from the most relevant document
    2. Run hybrid Top-K across the rest of the corpus
    3. Append any Top-K chunks that come from different sources (no overlap)
    """
    # Step 1 — identify and pull the full target document
    target_doc = identify_target_document(question, all_chunks)
    if not target_doc:
        return reciprocal_rank_fusion(
            retrieve_semantic(question, TOP_K),
            retrieve_bm25(question, all_chunks, TOP_K)
        )[:FINAL_K]

    # Pass question so large documents get windowed correctly
    full_doc_chunks = retrieve_full_document(target_doc, all_chunks, question=question)
    print(f"  🎯 Target document: {target_doc} ({len(full_doc_chunks)} chunks)")

    # Step 2 — run hybrid Top-K but exclude the target document entirely
    outside_chunks = [c for c in all_chunks if c["source"] != target_doc]
    if not outside_chunks:
        return full_doc_chunks  # nothing else in the corpus

    # Filter semantic hits to outside chunks only
    outside_ids = {c["id"] for c in outside_chunks}
    semantic_hits = [h for h in retrieve_semantic(question, TOP_K) if h["id"] in outside_ids]
    bm25_hits = retrieve_bm25(question, outside_chunks, TOP_K)
    top_k_outside = reciprocal_rank_fusion(semantic_hits, bm25_hits)[:FINAL_K]

    # Step 3 — append only if no source overlap with target doc
    appended = []
    for chunk in top_k_outside:
        if chunk["source"] != target_doc:
            appended.append(chunk)
            print(f"  ➕ Appended from: {chunk['source']} — {chunk['text'][:60]}...")

    return full_doc_chunks + appended


# --- Prompting ---

def is_aggregate_query(question: str) -> bool:
    q = question.lower()
    return any(trigger in q for trigger in AGGREGATE_TRIGGERS)

def load_prompt_template() -> str:
    with open("prompt_template.txt", "r", encoding="utf-8") as f:
        return f.read()


def build_prompt(question: str, chunks: list[dict], aggregate: bool) -> str:
    context = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in chunks
    )
    instruction = (
        "List all relevant items found in the context below. Be complete and thorough."
        if aggregate else
        "Answer the question using ONLY the context below. If the answer isn't in the context, say 'I don't know based on my notes.'"
    )
    template = load_prompt_template()
    return template.format(instruction=instruction, context=context, question=question)


# --- Generation ---

def generate(prompt: str, aggregate: bool) -> None:
    max_tokens = 2048 if aggregate else 1024

    stream = llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        stream=True
    )

    print("💬 Answer: ", end="", flush=True)
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
    print()

    # Token usage after stream
    try:
        usage = chunk.x_groq.usage
        print(f"\n  📊 Tokens — input: {usage.prompt_tokens}, output: {usage.completion_tokens}")
    except Exception:
        pass

# --- Main loop ---

def query(question: str):
    print(f"\n🔍 Question: {question}")
    all_chunks = load_all_chunks()
    aggregate = is_aggregate_query(question)

    if aggregate:
        print("  📋 Aggregate query — combined retrieval")
        chunks = retrieve_combined(question, all_chunks)
    else:
        print("  🔎 Specific query — hybrid Top-K")
        chunks = reciprocal_rank_fusion(
            retrieve_semantic(question, TOP_K),
            retrieve_bm25(question, all_chunks, TOP_K)
        )[:FINAL_K]

    print(f"  📄 Sending {len(chunks)} chunks to LLM\n")
    generate(build_prompt(question, chunks, aggregate), aggregate)


if __name__ == "__main__":
    while True:
        q = input("\nAsk a question (or 'quit'): ").strip()
        if q.lower() == "quit":
            break
        query(q)