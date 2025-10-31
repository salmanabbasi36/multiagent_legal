from __future__ import annotations
from typing import List, Dict, Any
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

class RAG:
    def __init__(self, index_dir: str, embed_model: str, top_k: int = 5):
        # Force CPU for embeddings to avoid unexpected GPU OOM on shared nodes
        self.embeddings = HuggingFaceEmbeddings(model_name=embed_model, model_kwargs={"device": "cpu"})
        self.vs = FAISS.load_local(index_dir, self.embeddings, allow_dangerous_deserialization=True)
        self.top_k = top_k

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        hits = self.vs.similarity_search_with_score(query, k=self.top_k)
        results = []
        for doc, score in hits:
            results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score),
            })
        return results