import json
import time
import mlflow
import chromadb
import numpy as np
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from query import (
    load_all_chunks,
    is_aggregate_query,
    retrieve_combined,
    reciprocal_rank_fusion,
    retrieve_semantic,
    retrieve_bm25,
    build_prompt,
    TOP_K,
    FINAL_K,
    MODEL,
)

load_dotenv()

#  Setup
llm = Groq()
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
EVAL_DATASET = "eval_dataset.json"


#  Metrics

def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def score_answer_relevance(question: str, answer: str) -> float:
    """
    How relevant is the answer to the question?
    Measured by cosine similarity between their embeddings.
    """
    q_emb = embed_model.encode(question).tolist()
    a_emb = embed_model.encode(answer).tolist()
    return cosine_similarity(q_emb, a_emb)


def score_faithfulness(answer: str, chunks: list[dict], sample_size: int = 5) -> float:
    """
    Is the answer grounded in the retrieved chunks?
    Splits answer into sentences, checks each against chunks,
    returns the fraction that are supported.
    """
    sentences = [s.strip() for s in answer.split(".") if s.strip()]
    if not sentences:
        return 0.0

    # Sample to avoid sending too many embeddings
    sentences = sentences[:sample_size]
    chunk_texts = [c["text"] for c in chunks]
    chunk_embs = embed_model.encode(chunk_texts).tolist()

    supported = 0
    for sentence in sentences:
        s_emb = embed_model.encode(sentence).tolist()

        # Reviews the cosine similarity retrieved chunks and the generated answer's sentences.
        # If the similarity is higher than 0.5, the sentence is supported -> increased faithfulness.
        sims = [cosine_similarity(s_emb, c_emb) for c_emb in chunk_embs]
        if max(sims) > 0.5:   # threshold: sentence is "supported" by at least one chunk
            supported += 1

    return supported / len(sentences)


def score_context_recall(ground_truth: str, chunks: list[dict]) -> float:
    """
    Does the retrieved context contain the information in the ground truth?
    Measured by cosine similarity between ground truth and best matching chunk.
    """
    gt_emb = embed_model.encode(ground_truth).tolist()
    chunk_embs = embed_model.encode([c["text"] for c in chunks]).tolist()
    sims = [cosine_similarity(gt_emb, c_emb) for c_emb in chunk_embs]
    return max(sims)


def generate_answer(prompt: str) -> str:
    response = llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024,
        stream=False
    )
    return response.choices[0].message.content.strip()


#  Evaluation runner

def evaluate():
    with open(EVAL_DATASET, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    all_chunks = load_all_chunks()

    results = []

    with mlflow.start_run(run_name="rag_evaluation"):

        # Log config
        mlflow.log_params({
            "model": MODEL,
            "top_k": TOP_K,
            "final_k": FINAL_K,
            "dataset_size": len(dataset),
            "embed_model": "all-MiniLM-L6-v2"
        })
        mlflow.log_artifact("prompt_template.txt")

        for i, item in enumerate(dataset):
            question = item["question"]
            ground_truth = item["ground_truth"]
            q_type = item.get("type", "specific")

            print(f"\n[{i+1}/{len(dataset)}] {question}")

            # Retrieve
            t0 = time.time()
            if is_aggregate_query(question):
                chunks = retrieve_combined(question, all_chunks)
            else:
                chunks = reciprocal_rank_fusion(
                    retrieve_semantic(question, TOP_K),
                    retrieve_bm25(question, all_chunks, TOP_K)
                )[:FINAL_K]
            retrieval_time = time.time() - t0

            # Generate
            t0 = time.time()
            prompt = build_prompt(question, chunks, is_aggregate_query(question))
            answer = generate_answer(prompt)
            generation_time = time.time() - t0

            # Score
            relevance = score_answer_relevance(question, answer)
            faithfulness = score_faithfulness(answer, chunks)
            recall = score_context_recall(ground_truth, chunks)

            print(f"  relevance:   {relevance:.3f}")
            print(f"  faithfulness:{faithfulness:.3f}")
            print(f"  recall:      {recall:.3f}")
            print(f"  answer: {answer[:120]}...")

            results.append({
                "question": question,
                "type": q_type,
                "answer": answer,
                "ground_truth": ground_truth,
                "relevance": relevance,
                "faithfulness": faithfulness,
                "recall": recall,
                "retrieval_time": retrieval_time,
                "generation_time": generation_time,
                "chunks_retrieved": len(chunks)
            })

            # Log per-question metrics
            mlflow.log_metrics({
                f"q{i+1}_relevance": relevance,
                f"q{i+1}_faithfulness": faithfulness,
                f"q{i+1}_recall": recall,
                f"q{i+1}_retrieval_time": retrieval_time,
                f"q{i+1}_generation_time": generation_time,
            })

        # Aggregate metrics
        avg_relevance = np.mean([r["relevance"] for r in results])
        avg_faithfulness = np.mean([r["faithfulness"] for r in results])
        avg_recall = np.mean([r["recall"] for r in results])
        avg_retrieval_time = np.mean([r["retrieval_time"] for r in results])

        mlflow.log_metrics({
            "avg_relevance": avg_relevance,
            "avg_faithfulness": avg_faithfulness,
            "avg_recall": avg_recall,
            "avg_retrieval_time": avg_retrieval_time,
        })

        # Save full results as artifact
        with open("eval_results.json", "w") as f:
            json.dump(results, f, indent=2)
        mlflow.log_artifact("eval_results.json")

        print(f"\n{'='*50}")
        print(f"EVALUATION SUMMARY")
        print(f"{'='*50}")
        print(f"  Avg Relevance:    {avg_relevance:.3f}")
        print(f"  Avg Faithfulness: {avg_faithfulness:.3f}")
        print(f"  Avg Recall:       {avg_recall:.3f}")
        print(f"  Avg Retrieval:    {avg_retrieval_time:.2f}s")
        print(f"\nRun logged to MLflow. View with: mlflow ui")


if __name__ == "__main__":
    evaluate()