import hashlib
import math
import re
from typing import Iterable, Literal, Optional

from mem0.embeddings.base import EmbeddingBase

try:
    from langchain.embeddings.base import Embeddings
except ImportError:  # pragma: no cover
    Embeddings = object


class HashEmbedding(EmbeddingBase):
    def embed(self, text, memory_action: Optional[Literal["add", "search", "update"]] = None):
        dims = int(getattr(self.config, "embedding_dims", None) or 384)
        vector = [0.0] * dims
        tokens = re.findall(r"[\w']+", str(text).lower())
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % dims
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[bucket] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
        return vector


class HashLangchainEmbeddings(Embeddings):
    def __init__(self, embedding_dims: int = 384):
        self.embedding_dims = embedding_dims

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.embedding_dims
        tokens = re.findall(r"[\w']+", str(text).lower())
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.embedding_dims
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[bucket] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)
