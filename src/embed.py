import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


def embed_texts(texts, model_name=EMBEDDING_MODEL):
    """Return one float32 vector per text."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    model = SentenceTransformer(model_name)
    vectors = model.encode(
        list(texts),
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_chunks(chunks, model_name=EMBEDDING_MODEL):
    """Embed records produced by chunk.chunk_documents."""
    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(texts, model_name=model_name)
    if len(embeddings) != len(chunks):
        raise RuntimeError("embedding count does not match chunk count")
    return vectors


if __name__ == "__main__":
    from chunk import chunk_documents

    from ingest import load_pdfs

    chunks = chunk_documents(load_pdfs())
    vectors = embed_chunks(chunks)
    print(f"chunks: {len(chunks)}")
    print(f"vectors: {vectors.shape}")
