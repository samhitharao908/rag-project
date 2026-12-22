import json
import os

import faiss
import numpy as np

from config import INDEX_FILE, META_FILE
from embed import embed_chunks


def build_index(chunks, index_path=INDEX_FILE, meta_path=META_FILE):
    """Embed chunks and write a FAISS index plus aligned metadata."""
    if not chunks:
        raise ValueError("no chunks to index")

    vectors = np.ascontiguousarray(embed_chunks(chunks), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise RuntimeError("embedding rows do not match chunks")

    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)

    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    metadata = [
        {
            "source": chunk["source"],
            "page": chunk["page"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
        }
        for chunk in chunks
    ]
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle)
    return index


def load_index(index_path=INDEX_FILE, meta_path=META_FILE):
    """Load the FAISS index and the metadata row for each vector."""
    index = faiss.read_index(index_path)
    with open(meta_path, encoding="utf-8") as handle:
        metadata = json.load(handle)
    if index.ntotal != len(metadata):
        raise RuntimeError("index rows do not match metadata")
    return index, metadata


if __name__ == "__main__":
    from chunk import chunk_documents

    from ingest import load_pdfs

    chunks = chunk_documents(load_pdfs())
    index = build_index(chunks)
    print(f"chunks: {len(chunks)}")
    print(f"index: {index.ntotal}")
