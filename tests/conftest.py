import sys
from types import ModuleType

class MockSentenceTransformer:
    def __init__(self, *args, **kwargs):
        pass
    def encode(self, texts, *args, **kwargs):
        import numpy as np
        if isinstance(texts, str):
            texts = [texts]
        return np.random.randn(len(texts), 4).astype("float32")

st_mod = ModuleType("sentence_transformers")
st_mod.SentenceTransformer = MockSentenceTransformer
sys.modules["sentence_transformers"] = st_mod

torch_mod = ModuleType("torch")
sys.modules["torch"] = torch_mod

openai_mod = ModuleType("openai")
sys.modules["openai"] = openai_mod
