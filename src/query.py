import numpy as np

from build_index import load_index
from embed import embed_texts


def search(query, k=5, index=None, metadata=None):
    """Return up to k chunks, best match first."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    if index is None or metadata is None:
        index, metadata = load_index()
    if not metadata:
        return []

    query_vector = np.ascontiguousarray(embed_texts([query]), dtype=np.float32)
    distances, indices = index.search(query_vector, len(metadata))
    ranked = _rank_matches(distances[0], indices[0], k)

    hits = []
    for score, row, distance in ranked:
        item = metadata[row]
        hits.append(
            {
                "source": item["source"],
                "page": item["page"],
                "chunk_index": item["chunk_index"],
                "text": item["text"],
                "score": score,
                "distance": distance,
            }
        )
    return hits


def _match_score(distance):
    return distance / (1.0 + distance)


def _rank_matches(distances, indices, k):
    scored = []
    for distance, row in zip(distances, indices, strict=True):
        row = int(row)
        if row < 0:
            continue
        distance = float(distance)
        scored.append((_match_score(distance), row, distance))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:k]


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "What are the main climate risks?"
    for hit in search(question):
        print(
            f"{hit['source']} page {hit['page']} "
            f"chunk {hit['chunk_index']} score {hit['score']:.3f}"
        )
        print(hit["text"][:300])
        print()
