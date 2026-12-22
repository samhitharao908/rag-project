import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

RAW_DATA_DIR = os.path.join(BASE_DIR, "data/raw")
INDEX_FILE = os.path.join(BASE_DIR, "index/vector_store.faiss")
META_FILE = os.path.join(BASE_DIR, "index/metadata.json")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
