"""Tests for in-memory response caching, retry backoff, and fallback failover."""

import asyncio
import numpy as np
import pytest
from app.cache import ResponseCache, SemanticCache
from app.providers.mock_provider import MockProvider
from app.reliability import ReliabilityManager


@pytest.mark.asyncio
async def test_cache_hit_and_eviction():
    cache = ResponseCache(max_entries=2, ttl_seconds=60)
    messages = [{"role": "user", "content": "What is Python?"}]
    key1 = cache.generate_key("model-a", messages, 0.7)
    key2 = cache.generate_key("model-b", messages, 0.7)
    key3 = cache.generate_key("model-c", messages, 0.7)

    # Store entries
    await cache.set(key1, {"data": "response 1"})
    await cache.set(key2, {"data": "response 2"})

    assert (await cache.get(key1)) == {"data": "response 1"}

    # Add 3rd entry -> should evict LRU (key2 since key1 was accessed)
    await cache.set(key3, {"data": "response 3"})
    assert (await cache.get(key2)) is None  # evicted
    assert (await cache.get(key1)) is not None  # preserved
    assert (await cache.get(key3)) is not None


@pytest.mark.asyncio
async def test_retry_on_transient_failure():
    mock_provider = MockProvider()
    mock_provider.set_forced_failures(2)  # Fail first 2 attempts, 3rd succeeds

    manager = ReliabilityManager(max_retries=3, base_backoff=0.01, max_backoff=0.05)
    messages = [{"role": "user", "content": "Ping"}]

    resp, retries, fallback_used = await manager.execute_with_resilience(
        provider=mock_provider,
        primary_model="test-primary",
        messages=messages,
    )

    assert resp is not None
    assert retries == 2
    assert fallback_used is False


@pytest.mark.asyncio
async def test_automatic_fallback_when_primary_exhausted():
    mock_provider = MockProvider()
    mock_provider.set_forced_failures(3)  # Fails 3 primary attempts (initial + 2 retries), fallback succeeds

    manager = ReliabilityManager(max_retries=2, base_backoff=0.01, max_backoff=0.05)
    messages = [{"role": "user", "content": "Critical task"}]

    resp, retries, fallback_used = await manager.execute_with_resilience(
        provider=mock_provider,
        primary_model="failing-primary-model",
        messages=messages,
        fallback_model="backup-model",
    )

    assert resp is not None
    assert fallback_used is True


def _test_embedder(text: str) -> np.ndarray:
    """Deterministic unit-vector embedder for fast offline semantic cache tests."""
    lower = text.lower()
    if "france" in lower or "paris" in lower:
        return np.array([1.0, 0.1, 0.0], dtype=np.float32)
    if "france" not in lower and "capital" in lower and "japan" in lower:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if "python" in lower:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return np.array([0.5, 0.5, 0.5], dtype=np.float32)


@pytest.mark.asyncio
async def test_semantic_cache_similarity_hit_and_miss():
    sem_cache = SemanticCache(threshold=0.90, max_entries=10, ttl_seconds=60, embed_fn=_test_embedder)

    await sem_cache.set("What is the capital of France?", "mock-cheap", {"answer": "Paris"})

    # Semantically similar paraphrase -> hit
    hit, score = await sem_cache.get("Tell me France's capital city", "mock-cheap")
    assert hit == {"answer": "Paris"}
    assert score >= 0.90

    # Different topic -> miss
    miss, low_score = await sem_cache.get("What is the capital of Japan?", "mock-cheap")
    assert miss is None
    assert low_score < 0.90

    # Different model or different system prompt -> isolated miss
    diff_model, _ = await sem_cache.get("Tell me France's capital city", "mock-strong")
    assert diff_model is None

    diff_sys, _ = await sem_cache.get(
        "Tell me France's capital city", "mock-cheap", system_prompt="Answer in Spanish"
    )
    assert diff_sys is None


@pytest.mark.asyncio
async def test_semantic_cache_lru_eviction():
    sem_cache = SemanticCache(threshold=0.90, max_entries=2, ttl_seconds=60, embed_fn=_test_embedder)

    await sem_cache.set("What is the capital of France?", "mock-cheap", {"answer": "Paris"})
    await sem_cache.set("What is the capital of Japan?", "mock-cheap", {"answer": "Tokyo"})

    # Access France -> refreshes its LRU position so Japan becomes least recently used
    hit, _ = await sem_cache.get("Tell me France's capital", "mock-cheap")
    assert hit == {"answer": "Paris"}

    # Insert 3rd entry -> should evict Japan
    await sem_cache.set("Explain Python decorators", "mock-cheap", {"answer": "Python"})

    assert await sem_cache.size() == 2
    france_hit, _ = await sem_cache.get("What is the capital of France?", "mock-cheap")
    japan_miss, _ = await sem_cache.get("What is the capital of Japan?", "mock-cheap")
    python_hit, _ = await sem_cache.get("Explain Python decorators", "mock-cheap")

    assert france_hit == {"answer": "Paris"}
    assert japan_miss is None
    assert python_hit == {"answer": "Python"}


@pytest.mark.asyncio
async def test_semantic_cache_ttl_expiration():
    sem_cache = SemanticCache(threshold=0.90, max_entries=10, ttl_seconds=1, embed_fn=_test_embedder)

    await sem_cache.set("What is the capital of France?", "mock-cheap", {"answer": "Paris"}, custom_ttl=0.05)
    hit, _ = await sem_cache.get("Tell me France's capital", "mock-cheap")
    assert hit == {"answer": "Paris"}

    await asyncio.sleep(0.08)
    expired_miss, _ = await sem_cache.get("Tell me France's capital", "mock-cheap")
    assert expired_miss is None
    assert await sem_cache.size() == 0
