# 1. Data Observation, Preparation and Goals
- Based on the 'ML Engineer Assessment', the goals are to building a system that return useful, accurate, and grounded answers depends document corpus
- Hence, classficiation and other complex ML techniques are not fits in this goal, semantic search would be the final answer.
- If aims for semantic search, I decided to do similarity points on vector db through RAG.

- Download the AGORA dataset from Kaggle and place the CSV files and fulltext folder under data/raw/.

- Based on intitial observation through Excel, I noticed:
    - documents.csv: Consists of AI governance documents, with AGORA ID as the key. Consists lots of relavant data from different .csv, such as collections from collections.csv
    - segments.csv: Provides segment-level text and summaries, divide by segment position
    - collections.csv: Consists of 10 different categories, with description
    - authorities.csv: Consists of authorities/jurisdictions based on different nation
    - fulltext: The full text .txt with DocumentID files, already been segmented in segments.csv

- Based on documents.csv info, I observed there's too much info for my RAG system.

- To make my RAG system able to return useful, accurate, and grounded answers, a cleaner segment table should be construct. The choosen column need to support one of these needs:
    - retrieval
    - answer generation
    - citation
    - metadata filtering
    - quality/trust signal

- For retrieval, segments.csv have what I wants, which is the actual text chunks.

- Both of the files represent the AGORA document identifier. I used an inner join so every indexed segment has document metadata for citation. This dropped unmatched segment rows, but improves answer grounding because retrieved context can always be linked back to a document name, authority, date, and source link.

- The system should only return answer using retrieved text, if the context is weak the system should say it does not have enough evidence instead.

- Clean segment table need to be construct for RAG, segment-level embeddings would be used rather than full-document embeddings for more precise retrieval.

- The final output should in format of:
    - Answers:
    - Retrieved Sources:
        - official name | segment_id | similarity score
        - Authority:
        - Activity Date:
        - Source:
        - Text:

    

# 2. Embedding query, vector db, and retrieval (RAG)
- To achieve the project in 48 hours, I decided to:
    - chose light-weight embedding models sentence-transformers/all-MiniLM-L6-v2 which only requires minimum memory with 384 dense vector.
    - chose light-weight vector db which is Faiss instead of ChromaDB or Qdrant which requires tools to execute.

- To optimize time on retrieval, I decided to choose rapid fast .parquet to store the metadata instead of searching through .csv

- I use an external LLM API for answer generation to avoid bundling large model weights in the repository. The repository contains only the retrieval and orchestration code. Users needs to provide their own API key.

- In this case, I used free LLM api key from google AI studio, user need to login and generate it's own api key.

- Set GEMINI_API_KEY before running:
    Windows PowerShell:
    $env:GEMINI_API_KEY="your-api-key"

    then run:
    streamlit run streamlit_app.py




        
