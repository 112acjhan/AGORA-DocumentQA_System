import os
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

# Load the CSV files
cleaned_segments = pd.read_csv('data/processed/clean_segments.csv')

# Combining document title and segment text for embedding
# Since some segments may refers to 'this Act' or 'the Secretary'
# this actually gives useful context for the embedding model
cleaned_segments['embedding_text'] = (
    cleaned_segments['official_name'] + '\n\n' + cleaned_segments['text'].fillna('')
)


# Initialize the embedding model
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2') # 384 dimensions dense vector

embedding = model.encode(
    cleaned_segments['embedding_text'].tolist(), 
    show_progress_bar=True,
    normalize_embeddings=True
    )

dimensions = embedding.shape[1] # Should be 384 for the all-MiniLM-L6-v2 model


# Build the FAISS index
index = faiss.IndexFlatIP(dimensions)
index.add(embedding)

os.makedirs("index", exist_ok=True)

faiss.write_index(index, "index/agora.faiss")

# Follow the format I did in data processing for RAG
metadata_columns = [
    "segment_id",
    "document_id",
    "segment_position",
    "text",
    "segment_summary",
    "official_name",
    "authority",
    "collections",
    "activity_status",
    "activity_date",
    "source_link",
    "document_annotated",
    "document_validated",
    "segment_annotated",
    "segment_validated",
    "segment_machine_generated_warning",
    "document_machine_generated_warning",
]

cleaned_segments[metadata_columns].to_parquet(
    "index/metadata.parquet",
    index=False
)