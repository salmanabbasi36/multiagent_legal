from pathlib import Path
import pytest
from src.utils.config import load_config
from src.rag.ingest import ingest_corpus
from src.rag.retriever import RAG

def test_ingest_and_retrieve(tmp_path: Path):
    cfg = load_config("configs/default.yaml")
    embed_model = cfg["retriever"]["embed_model"]
    # Skip in environments without the local embedding model path
    if embed_model and not Path(embed_model).exists():
        pytest.skip("Local embedding model path not available; skipping offline test.")

    raw = tmp_path / "raw"
    idx = tmp_path / "index"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "statute.txt").write_text("Section 1: It is unlawful to trespass.\nSection 2: Penalties include fines.", encoding="utf-8")

    ingest_corpus(str(raw), str(idx), chunk_size=64, chunk_overlap=8, embed_model=embed_model)
    rag = RAG(str(idx), embed_model, 3)
    hits = rag.retrieve("What are penalties for trespass?")
    assert len(hits) > 0