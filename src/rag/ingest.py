from __future__ import annotations
from pathlib import Path
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

def ingest_corpus(raw_dir: str, index_dir: str, chunk_size: int = 1000, chunk_overlap: int = 150, embed_model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
    raw = Path(raw_dir)
    idx = Path(index_dir)
    idx.mkdir(parents=True, exist_ok=True)

    files = list(raw.rglob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt files found in {raw_dir}")

    docs = []
    for f in files:
        loader = TextLoader(str(f), encoding="utf-8")
        docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)

    # Force CPU for embeddings to avoid unexpected GPU OOM on shared nodes
    embeddings = HuggingFaceEmbeddings(model_name=embed_model, model_kwargs={"device": "cpu"})
    vs = FAISS.from_documents(chunks, embedding=embeddings)
    vs.save_local(str(idx))