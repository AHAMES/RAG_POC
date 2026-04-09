import ollama
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# --- Config ---
TOP_K = 5        # retrieve more candidates before fusion
FINAL_K = 3      # how many to send to the LLM after reranking
MODEL = "mistral"
RRF_K = 60       # RRF constant, 60 is the standard default

# --- Setup ---
client = chromadb.PersistentClient(path=".chromadb")
collection = client.get_or_create_collection("knowledge-base")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")


def load_all_chunks() -> list[dict]:
    """Pull everything from ChromaDB to build the BM25 index."""
    results = collection.get(include=["documents", "metadatas"])
    return [
        {"id": id_, "text": doc, "source": meta["source"]}
        for id_, doc, meta in zip(
            results["ids"],
            results["documents"],
            results["metadatas"]
        )
    ]


def reciprocal_rank_fusion(
    semantic_hits: list[dict],
    bm25_hits: list[dict],
    k: int = RRF_K
) -> list[dict]:
    """Merge two ranked lists into one using RRF scoring."""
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


def retrieve_semantic(question: str, all_chunks: list[dict]) -> list[dict]:
    embedding = embed_model.encode(question).tolist()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"]
    )
    hits = []
    for id_, doc, meta, dist in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        hits.append({"id": id_, "text": doc, "source": meta["source"], "score": dist})
    return hits


def retrieve_bm25(question: str, all_chunks: list[dict]) -> list[dict]:
    tokenized_corpus = [c["text"].lower().split() for c in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = question.lower().split()
    scores = bm25.get_scores(tokenized_query)

    # Pair each chunk with its BM25 score and sort
    scored = sorted(
        zip(all_chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )
    return [{"id": c["id"], "text": c["text"], "source": c["source"], "score": s}
            for c, s in scored[:TOP_K]]


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in chunks
    )
    return f"""You are a helpful assistant. Answer the question using ONLY the context below.
If the answer isn't in the context, say "I don't know based on my notes."

Context:
{context}

Question: {question}
Answer:"""


def query(question: str):
    print(f"\n🔍 Question: {question}\n")

    all_chunks = load_all_chunks()

    semantic_hits = retrieve_semantic(question, all_chunks)
    bm25_hits = retrieve_bm25(question, all_chunks)
    fused = reciprocal_rank_fusion(semantic_hits, bm25_hits)[:FINAL_K]

    print("📄 Retrieved chunks (after fusion):")
    for i, c in enumerate(fused):
        print(f"  [{i+1}] {c['source']} — {c['text'][:80]}...")

    prompt = build_prompt(question, fused)

    print("\n🤖 Generating answer...\n")
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    print("💬 Answer:", response["message"]["content"])


if __name__ == "__main__":
    while True:
        q = input("\nAsk a question (or 'quit'): ").strip()
        if q.lower() == "quit":
            break
        query(q)