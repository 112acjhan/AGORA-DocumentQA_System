import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

class Retriever:
    def __init__(self, 
                 index_path='index/agora.faiss', 
                 metadata_path='index/metadata.parquet', 
                 model_name='sentence-transformers/all-MiniLM-L6-v2'):
        self.index = faiss.read_index(index_path)
        self.metadata = pd.read_parquet(metadata_path)
        self.model = SentenceTransformer(model_name)
    
    def retrieve(self, query, top_k=5, candidate_k=20, diverse_by_document=True):
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )

        # similarity_scores, indices = self.index.search(query_embedding, top_k)
        similarity_scores, indices = self.index.search(query_embedding, candidate_k)
        results = []

        for score, idx in zip(similarity_scores[0], indices[0]):
            if idx == -1:
                continue

            metadata_row = self.metadata.iloc[idx].to_dict() # Convert Series to dict to skip pandas warning
            metadata_row['similarity_score'] = float(score)
            results.append(metadata_row)
        

        # In this case, I decide to return non-duplicate documents by default
        # for more accurate and diverse answers
        if not diverse_by_document:
            return results[:top_k]
        
        unique_results = []
        seen_documents_ids = set()

        for result in results:
            document_id = result['document_id']

            if document_id in seen_documents_ids:
                continue

            unique_results.append(result)
            seen_documents_ids.add(document_id)

            if len(unique_results) >= top_k:
                break

        return unique_results
