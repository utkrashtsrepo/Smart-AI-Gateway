"""In-memory response caching (exact-match and semantic) with TTL and LRU eviction."""

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from app.config import get_settings

logger = logging.getLogger("gateway.cache")


class CacheEntry:
    def __init__(self, data: Dict[str, Any], expires_at: float):
        self.data = data
        self.expires_at = expires_at


class ResponseCache:
    """Async-safe in-memory LRU response cache with TTL."""

    def __init__(self, max_entries: Optional[int] = None, ttl_seconds: Optional[int] = None):
        settings = get_settings()
        self.max_entries = max_entries or settings.CACHE_MAX_ENTRIES
        self.ttl_seconds = ttl_seconds or settings.CACHE_TTL_SECONDS
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()

    def generate_key(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Create a deterministic SHA-256 fingerprint for the request payload."""
        payload = {
            "model": model.strip().lower(),
            "messages": [
                {"role": m.get("role"), "content": m.get("content", "").strip()}
                for m in messages
            ],
            "temperature": round(temperature, 2),
            "max_tokens": max_tokens,
        }
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    async def get(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached response if key exists and has not expired."""
        entry = self._cache.get(key)
        if entry is None:
            return None

        now = time.time()
        if now > entry.expires_at:
            # Expired -> prune
            del self._cache[key]
            return None

        # Move to end for LRU refresh
        self._cache.move_to_end(key)
        return entry.data

    async def set(self, key: str, data: Dict[str, Any], custom_ttl: Optional[int] = None) -> None:
        """Store response with expiration timestamp, evicting oldest if capacity reached."""
        ttl = custom_ttl or self.ttl_seconds
        expires_at = time.time() + ttl

        if key in self._cache:
            self._cache.move_to_end(key)
        elif len(self._cache) >= self.max_entries:
            # Evict least recently used (first item in OrderedDict)
            self._cache.popitem(last=False)

        self._cache[key] = CacheEntry(data=data, expires_at=expires_at)

    async def clear(self) -> None:
        """Clear all entries in cache."""
        self._cache.clear()

    async def size(self) -> int:
        """Current number of cached entries."""
        return len(self._cache)


class SemanticCacheEntry:
    """Stores a normalized embedding vector alongside its response payload and metadata."""

    def __init__(
        self,
        vector: np.ndarray,
        model: str,
        system_hash: str,
        data: Dict[str, Any],
        expires_at: float,
    ):
        self.vector = vector
        self.model = model
        self.system_hash = system_hash
        self.data = data
        self.expires_at = expires_at


class SemanticCache:
    """In-memory semantic cache using cosine similarity with LRU eviction and TTL expiration."""

    def __init__(
        self,
        threshold: Optional[float] = None,
        max_entries: Optional[int] = None,
        ttl_seconds: Optional[int] = None,
        embedding_model: Optional[str] = None,
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
    ):
        settings = get_settings()
        self.threshold = threshold if threshold is not None else settings.SEMANTIC_CACHE_THRESHOLD
        self.max_entries = max_entries or settings.SEMANTIC_CACHE_MAX_ENTRIES
        self.ttl_seconds = ttl_seconds or settings.SEMANTIC_CACHE_TTL_SECONDS
        self.embedding_model = embedding_model or settings.SEMANTIC_EMBEDDING_MODEL
        self._custom_embed_fn = embed_fn
        self._embedder: Any = None
        self._cache: OrderedDict[str, SemanticCacheEntry] = OrderedDict()

    def _get_embedder(self) -> Any:
        """Lazily initialize fastembed TextEmbedding to avoid slow startup on import."""
        if self._embedder is None:
            from fastembed import TextEmbedding

            self._embedder = TextEmbedding(model_name=self.embedding_model)
        return self._embedder

    def _compute_embedding_sync(self, text: str) -> np.ndarray:
        """Compute L2-normalized embedding vector synchronously."""
        if self._custom_embed_fn is not None:
            vec = np.asarray(self._custom_embed_fn(text), dtype=np.float32)
        else:
            embedder = self._get_embedder()
            vec = np.asarray(next(embedder.embed([text])), dtype=np.float32)

        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0.0 else vec

    async def _get_embedding(self, text: str) -> np.ndarray:
        """Offload CPU-bound embedding inference from the async event loop."""
        return await asyncio.to_thread(self._compute_embedding_sync, text)

    @staticmethod
    def _hash_system_prompt(system_prompt: str) -> str:
        return hashlib.sha256(system_prompt.strip().encode("utf-8")).hexdigest()

    @staticmethod
    def _make_entry_key(model: str, system_hash: str, prompt: str) -> str:
        raw = f"{model.strip().lower()}:{system_hash}:{prompt.strip()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def get(
        self,
        prompt: str,
        model: str,
        system_prompt: str = "",
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        """Find the most semantically similar non-expired entry for the model and system prompt."""
        if not self._cache:
            return None, 0.0

        query_vec = await self._get_embedding(prompt)
        clean_model = model.strip().lower()
        sys_hash = self._hash_system_prompt(system_prompt)
        now = time.time()

        expired_keys: List[str] = []
        best_key: Optional[str] = None
        best_score: float = 0.0

        for key, entry in self._cache.items():
            if now > entry.expires_at:
                expired_keys.append(key)
                continue
            if entry.model != clean_model or entry.system_hash != sys_hash:
                continue

            score = float(np.dot(query_vec, entry.vector))
            if score > best_score:
                best_score = score
                best_key = key

        for key in expired_keys:
            del self._cache[key]

        if best_key is not None and best_score >= self.threshold:
            # Refresh LRU position on hit
            self._cache.move_to_end(best_key)
            return self._cache[best_key].data, best_score

        return None, best_score

    async def set(
        self,
        prompt: str,
        model: str,
        data: Dict[str, Any],
        system_prompt: str = "",
        custom_ttl: Optional[int] = None,
    ) -> None:
        """Store normalized embedding and response payload with LRU eviction and TTL."""
        vec = await self._get_embedding(prompt)
        clean_model = model.strip().lower()
        sys_hash = self._hash_system_prompt(system_prompt)
        key = self._make_entry_key(clean_model, sys_hash, prompt)

        ttl = custom_ttl or self.ttl_seconds
        expires_at = time.time() + ttl

        if key in self._cache:
            self._cache.move_to_end(key)
        elif len(self._cache) >= self.max_entries:
            # Evict least recently used (first item in OrderedDict)
            self._cache.popitem(last=False)

        self._cache[key] = SemanticCacheEntry(
            vector=vec,
            model=clean_model,
            system_hash=sys_hash,
            data=data,
            expires_at=expires_at,
        )

    async def clear(self) -> None:
        """Clear all entries in semantic cache."""
        self._cache.clear()

    async def size(self) -> int:
        """Current number of cached entries."""
        return len(self._cache)


# Global cache instances
response_cache = ResponseCache()
semantic_cache = SemanticCache()
