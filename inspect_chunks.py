import chromadb
from collections import Counter

client = chromadb.PersistentClient(path=".chromadb")
collection = client.get_or_create_collection("knowledge-base")

results = collection.get(include=["documents", "metadatas"])

# Count chunks per source
counts = Counter(meta["source"] for meta in results["metadatas"])

print(f"Total chunks: {collection.count()}\n")
print(f"{'#':<5} {'Source':<50} {'Chunks':>6}")
print("-" * 63)
sources = sorted(counts.items(), key=lambda x: -x[1])
for i, (source, count) in enumerate(sources):
    print(f"{i:<5} {source:<50} {count:>6}")

# Interactive drill-down
while True:
    choice = input("\nEnter source # to inspect (or 'quit'): ").strip()
    if choice.lower() == "quit":
        break
    try:
        source_name = sources[int(choice)][0]
    except (ValueError, IndexError):
        print("Invalid choice.")
        continue

    # Pull all chunks for that source in order
    chunks = [
        (meta["chunk"], doc)
        for doc, meta in zip(results["documents"], results["metadatas"])
        if meta["source"] == source_name
    ]
    chunks.sort(key=lambda x: x[0])

    print(f"\n{'='*63}")
    print(f"Source: {source_name} ({len(chunks)} chunks)")
    print(f"{'='*63}")

    for idx, (chunk_num, text) in enumerate(chunks):
        print(f"\n--- Chunk {chunk_num} ---")
        print(text)
        if (idx + 1) % 5 == 0:
            cont = input("\n[Enter to continue, 'quit' to stop] ").strip()
            if cont.lower() == "quit":
                break