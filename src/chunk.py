from config import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_text(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split text into overlapping windows, breaking on whitespace when possible."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Prefer the last space in the second half of the window so words stay intact.
            snap = text.rfind(" ", start + chunk_size // 2, end)
            if snap != -1:
                end = snap
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks


def chunk_documents(docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Turn page records from ingest.load_pdfs into overlapping chunks."""
    chunks = []
    for doc in docs:
        pieces = chunk_text(doc["text"], chunk_size, chunk_overlap)
        for index, piece in enumerate(pieces):
            chunks.append(
                {
                    "source": doc["source"],
                    "page": doc["page"],
                    "chunk_index": index,
                    "text": piece,
                }
            )
    return chunks


if __name__ == "__main__":
    from ingest import load_pdfs

    docs = load_pdfs()
    chunks = chunk_documents(docs)
    print(f"pages: {len(docs)}")
    print(f"chunks: {len(chunks)}")
    if chunks:
        sample = chunks[0]
        print(f"{sample['source']} page {sample['page']} chunk {sample['chunk_index']}")
        print(sample["text"][:300])
