import ollama
import chromadb
from sentence_transformers import SentenceTransformer

# --- Config ---
TOP_K = 3                        # how many chunks to retrieve
MODEL = "mistral"                # ollama model to use

# --- Setup ---
client = chromadb.PersistentClient(path=".chromadb")
collection = client.get_or_create_collection("knowledge-base")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve(question: str) -> list[dict]:
    embedding = embed_model.encode(question).tolist()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"]
    )
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        chunks.append({"text": doc, "source": meta["source"], "score": dist})
    return chunks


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

    chunks = retrieve(question)

    print("📄 Retrieved chunks:")
    for i, c in enumerate(chunks):
        print(f"  [{i+1}] (score: {c['score']:.4f}) {c['source']} — {c['text'][:80]}...")

    prompt = build_prompt(question, chunks)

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