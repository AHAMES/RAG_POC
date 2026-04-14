# RAG Proof Of Concept

## Introduction

As a data scientist, a lot of my experience is related to the kind of data I work with that is available to from my clients. Very little of the data and the projects I work on have much to do about LLMs in general, which has caused a gap in the expected work experience in the past few years.

I did not completely lack knowledge at the start of this project, between courses on propiertery platforms at work and studying for interviews, I believe I gained a good understanding on the nature of RAGs and LLMs, however I still lacked the type of transferable experience in creating a system from the ground up. Hence: This project.

### What am I covering?

This project covers the lifecycle of a RAG project, Retrieval-Augmented-Generation. Where the code includes the ingestion of my data into a vector database, and the query needed to create a prompt using data retrieved from the database, and the generation using local LLMs like Mistral and online ones such as Groq. And the evaluation of the generated output.

### What I am not covering?

Deployments. I already have experience in deploying traditional ML models using FastAPI and packaging with Docker. While I still want to cover this due to the deployment taking place in a propiertery platform, LLMs are too significantly expensive. I shall therefore cover these in a different project.

### About myself (and my data)

I have been working as a data scientist for more than 5 years (as of writting, it will remain true however), but in my spare time, I play TableTop Role Playing Games (TTRPGs). I am using [Obsidian](https://obsidian.md/) to write my gaming notes.

When I started the project, I realized I can use my Obsidian markdown gaming notes, in addition to PDFs and .Canvas files. A part of my notes also included URLs for gaming mechanics and wikis, hence the creation of a crawling module. Due to privacy and copyright laws, I cannot publicaly share my data, but this project is compatible with any .md, .pdf, and .Canvas files, providing their directory is added in the .env file in INGEST_DIR variable.

## Tools used

This project was written for python 3.12, all the required libraries can be found in requirements.txt

### Data Ingestion & Parsing

+ pypdf — PDF text extraction
+ beautifulsoup4 — HTML parsing for the web crawler
+ requests — HTTP requests for the crawler
+ json (stdlib) — Canvas file parsing

### Embeddings & Vector Storage

+ sentence-transformers — Local embedding model (all-MiniLM-L6-v2)
+ chromadb — Local persistent vector database

### Retrieval

+ rank-bm25 — BM25 keyword retrieval (BM25Okapi)
+ numpy — Cosine similarity calculations for windowing and evaluation

### LLM Integration

+ ollama — Local LLM inference (Mistral, used in Layer 1)
+ groq — Groq API client (LLaMA 3.3 70B, current)
+ python-dotenv — API key management via .env

## Design Decisions

### Hybrid search (BM25 + Semantic)

While I would encourage people to more extensively test both approaches and compare against hybrid, this project is primarily a proof-of-concept. But for me, my notes containt specific keywords, nouns, names, items, factions, etc. Semantic search covered most of the data, but BM25 statistical search covered keywords, so combining both approaches with RRF made sense when creating this POC.

### Query routing

The query section contains a more complicated approach, where I use keywords to search for specific words such as "list". My data is structured as a personal wiki containing my original notes, and a lot of it contains tall lists with long descriptions of items, places, and characters. Limiting retrieval to any number of chunks may cause loss of context.

So if the question explicitly asks for lists, the retrieval will perform query routing to bring at least 20 chunks from a document starting from the most relevant chunk. This increases the retrieval time but ensures full lists are provided.

### Crawling and Document enrichment

The markdown files in my data are mainly for original personal notes, but some of these notes are merely made to mention places that already have existing wiki pages or PDF setting books, some of my notes are merely URLs to an external page. Retrieval needed to pull from both sources for the sake of completeness.

### Chunk size

Let's be honest. There are no correct answers here. If I wanted to make an extensive test for a production model, this is definitely one of the most important parameters to test for cost and retrieval speed in conjunction with the top k retrieved chunks.

### LLM choice

Initial testing used local models via Ollama (Mistral). The project was later migrated to Groq's API running LLaMA 3.3 70B. The preference on LLMs is currently based on upfront development costs only, not performance.
