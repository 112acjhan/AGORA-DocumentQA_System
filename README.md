# AGORA Document QA System

## Overview
This project builds a retrieval-augmented question-answering system over the AGORA AI governance document corpus. The system retrieves relevant document segments and uses an LLM to generate grounded answers with citations.

## Why RAG?
The assessment asks for useful, accurate, and grounded answers over a document corpus. I chose RAG instead of supervised classification because the corpus contains rich text but incomplete and partially unvalidated labels. In this case, RAG better matches open-ended question answering.

## Data
Download the AGORA dataset from Kaggle (https://www.kaggle.com/datasets/umerhaddii/ai-governance-documents-data) and place files under:

data/raw/

Required files:
- documents.csv
- segments.csv
- collections.csv
- authorities.csv
- fulltext/

## Data Preparation
I use `segments.csv` as the retrieval unit and join it with `documents.csv`:

segments.Document ID = documents.AGORA ID

I use an inner join so every indexed segment has document metadata for citation. The clean segment table keeps columns needed for:
- retrieval
- answer generation
- citation
- metadata filtering
- quality/trust signals

## System Design
Pipeline:

1. Clean and join document/segment data.
2. Create `embedding_text` from document title + segment text.
3. Generate embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
4. Store vectors in a local FAISS index.
5. Store metadata in Parquet.
6. Retrieve top-k relevant segments for a user question.
7. Send retrieved context to Gemini for grounded answer generation.

## Key Decisions
- Segment-level embeddings are used instead of full-document embeddings for more precise retrieval.
- FAISS is used because the corpus is small and local search is simpler than a hosted vector database.
- Metadata is stored in Parquet for faster loading and cleaner data types.
- An external LLM API is used to avoid committing large model weights.
- In this case, I used free LLM api key from google AI studio, user need to login and generate it's own api key.
- For broad questions, retrieval can deduplicate by document ID to improve source diversity.

## Setup
Install dependencies:
- pip install -r requirements.txt

Set Gemini API key:
- $env:GEMINI_API_KEY="your-api-key"

## Example Usage
- question: "What documents discuss AI impact assessments?"
- Answer:
    The retrieved documents discuss AI impact assessments as part of responsible AI governance, including requirements to document system impacts, review stakeholders, and evaluate potential risks.

    References:
    1. Document: Microsoft Responsible AI Standard, v2
    Authority: Private-sector companies
    Segment: 771_2

## Limitations
- Some summaries and tags may include unreviewed machine output.
- Some documents and segments are not validated.
- Segment retrieval may miss relevant context if the embedding model ranks it poorly.
- FAISS similarity scores are not calibrated probabilities.
- The system answers only from retrieved context and does not verify against live legal sources.
- Cloud LLM used instead of a clean local LLM

