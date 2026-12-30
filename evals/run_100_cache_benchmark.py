"""100-Query End-to-End Cache Benchmark: Exact + Semantic Hit Rate, Latency, and Cost Savings."""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

# Use MockProvider for fast, rate-limit-free 100-query execution while using
# real AutoRouter, real ResponseCache, real SemanticCache (fastembed), and real catalog pricing.
os.environ["USE_MOCK_PROVIDER"] = "true"

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.cache import response_cache, semantic_cache
from app.database import db_manager
from app.logger import LLMOpsLogger
from app.main import chat_completions
from app.schemas import ChatCompletionRequest, ChatMessage

RESULTS_FILE = ROOT_DIR / "evals" / "results" / "cache_100_benchmark.json"


def build_100_queries() -> List[Dict[str, str]]:
    """Construct a realistic 100-query traffic mix:
    - 30 unique base queries
    - 25 exact repeats
    - 30 semantic paraphrases
    - 15 distinct lookalike / edge-case queries
    """
    base_queries = [
        "What is the capital of France?",
        "How do I reverse a string in Python?",
        "Explain the CAP theorem in distributed systems.",
        "What is the HTTP status code for Too Many Requests?",
        "Summarize how exponential backoff with jitter works.",
        "Explain the benefits of microservices architecture.",
        "Write a Python function to check if a number is prime.",
        "How do I create a virtual environment using uv in Python?",
        "What is the difference between TCP and UDP?",
        "How does consistent hashing work in load balancing?",
        "What is the time complexity of binary search?",
        "Explain ACID properties in relational databases.",
        "How do I kill a process running on port 8000 in Windows?",
        "What is a circuit breaker pattern in distributed systems?",
        "How does LRU cache eviction work?",
        "What is the purpose of an index in PostgreSQL?",
        "Explain the difference between threads and async coroutines in Python.",
        "What is Docker multi-stage build and why use it?",
        "How do you prevent SQL injection in backend APIs?",
        "Explain what cosine similarity measures in vector search.",
        "What is the difference between REST and GraphQL?",
        "How does JWT authentication work?",
        "What is database sharding and when should you use it?",
        "Explain rate limiting using the token bucket algorithm.",
        "What is the role of a reverse proxy like Nginx?",
        "How do you handle deadlocks in concurrent programming?",
        "What is semantic caching for LLM gateways?",
        "Explain blue-green deployment strategy.",
        "How does FastAPI validate request payloads with Pydantic?",
        "What is the difference between horizontal and vertical scaling?",
    ]

    exact_repeats = base_queries[:25]

    paraphrases = [
        "Which city serves as France's capital?",
        "How can I reverse a string using Python?",
        "Explain CAP theorem for distributed systems",
        "Which HTTP status code means Too Many Requests?",
        "Explain how exponential backoff with jitter works.",
        "What are the advantages of using a microservices architecture?",
        "Create a Python function that checks whether a number is prime.",
        "How to make a Python virtualenv with uv?",
        "Compare TCP vs UDP protocols.",
        "Explain how consistent hashing distributes traffic across servers.",
        "What is the Big-O runtime of binary search?",
        "Describe ACID guarantees in SQL databases.",
        "How to terminate a process using port 8000 on Windows?",
        "Explain the circuit breaker pattern in microservices.",
        "How does Least Recently Used cache eviction operate?",
        "Why do we create indexes in PostgreSQL tables?",
        "Compare multithreading and asyncio coroutines in Python.",
        "Why use multi-stage builds in a Dockerfile?",
        "How can backend APIs defend against SQL injection attacks?",
        "How does cosine similarity work for comparing embeddings?",
        "Compare GraphQL and REST APIs.",
        "Explain how JSON Web Token authentication works.",
        "When should we shard a database and how does sharding work?",
        "How does the token bucket algorithm implement rate limiting?",
        "What does a reverse proxy such as Nginx do?",
        "How can we prevent deadlocks in concurrent systems?",
        "How does semantic caching work in an AI gateway?",
        "What is a blue-green deployment?",
        "How does Pydantic perform request validation in FastAPI?",
        "Compare vertical scaling vs horizontal scaling.",
    ]

    distinct_lookalikes = [
        "What is the capital of Germany?",
        "What is the capital of Japan?",
        "How do I sort a list in Python?",
        "Explain the PACELC theorem in distributed systems.",
        "What is the HTTP status code for Not Found?",
        "Explain the disadvantages of microservices architecture.",
        "Write a Python function to check if a number is even.",
        "How do I create a virtual environment using conda?",
        "What is QUIC protocol and how does it improve HTTP/3?",
        "What is the time complexity of quicksort?",
        "Explain BASE properties in NoSQL databases.",
        "How do you prevent Cross-Site Scripting (XSS) in web apps?",
        "What is gRPC and how does it use Protocol Buffers?",
        "Explain canary deployments in Kubernetes.",
        "What is the difference between a process and a thread?",
    ]

    workload: List[Dict[str, str]] = []
    for q in base_queries:
        workload.append({"type": "unique", "query": q})
    for q in exact_repeats:
        workload.append({"type": "exact_repeat", "query": q})
    for q in paraphrases:
        workload.append({"type": "paraphrase", "query": q})
    for q in distinct_lookalikes:
        workload.append({"type": "distinct_lookalike", "query": q})

    assert len(workload) == 100
    return workload


async def main() -> None:
    await db_manager.init_db()
    await response_cache.clear()
    await semantic_cache.clear()

    # Warm up the local ONNX embedding model once before timing queries
    await semantic_cache._get_embedding("warmup")

    workload = build_100_queries()

    exact_hits = 0
    semantic_hits = 0
    misses = 0

    latencies_all: List[float] = []
    latencies_exact: List[float] = []
    latencies_semantic: List[float] = []
    latencies_miss: List[float] = []

    actual_total_cost = 0.0
    uncached_baseline_cost = 0.0

    by_category: Dict[str, Dict[str, int]] = {}

    for idx, item in enumerate(workload, 1):
        cat = item["type"]
        by_category.setdefault(cat, {"total": 0, "exact_hit": 0, "semantic_hit": 0, "miss": 0})
        by_category[cat]["total"] += 1

        req = ChatCompletionRequest(
            model="auto",
            policy="auto",
            temperature=0.0,
            use_cache=True,
            messages=[ChatMessage(role="user", content=item["query"])],
        )
        resp = await chat_completions(req)
        meta = resp.gateway_metadata
        lat = float(meta["latency_ms"])
        latencies_all.append(lat)

        # Calculate what this call would have cost without caching
        hypothetical_cost = LLMOpsLogger.calculate_cost(
            meta["routed_model"],
            resp.usage.prompt_tokens,
            resp.usage.completion_tokens,
        )
        uncached_baseline_cost += hypothetical_cost

        if meta["cache_hit"]:
            ctype = meta.get("cache_type", "exact")
            if ctype == "semantic":
                semantic_hits += 1
                latencies_semantic.append(lat)
                by_category[cat]["semantic_hit"] += 1
            else:
                exact_hits += 1
                latencies_exact.append(lat)
                by_category[cat]["exact_hit"] += 1
        else:
            misses += 1
            actual_total_cost += float(meta["cost_usd"])
            latencies_miss.append(lat)
            by_category[cat]["miss"] += 1

    total_queries = len(workload)
    total_hits = exact_hits + semantic_hits
    hit_rate_pct = (total_hits / total_queries) * 100.0
    cost_saved = uncached_baseline_cost - actual_total_cost
    cost_savings_pct = (cost_saved / uncached_baseline_cost * 100.0) if uncached_baseline_cost > 0 else 0.0

    avg_all = sum(latencies_all) / len(latencies_all)
    avg_exact = sum(latencies_exact) / len(latencies_exact) if latencies_exact else 0.0
    avg_sem = sum(latencies_semantic) / len(latencies_semantic) if latencies_semantic else 0.0
    avg_miss = sum(latencies_miss) / len(latencies_miss) if latencies_miss else 0.0

    summary: Dict[str, Any] = {
        "total_queries": total_queries,
        "exact_hits": exact_hits,
        "semantic_hits": semantic_hits,
        "total_cached_hits": total_hits,
        "cache_misses": misses,
        "cache_hit_rate_pct": round(hit_rate_pct, 2),
        "exact_hit_rate_pct": round((exact_hits / total_queries) * 100.0, 2),
        "semantic_hit_rate_pct": round((semantic_hits / total_queries) * 100.0, 2),
        "avg_latency_all_ms": round(avg_all, 2),
        "avg_latency_exact_hit_ms": round(avg_exact, 2),
        "avg_latency_semantic_hit_ms": round(avg_sem, 2),
        "avg_latency_miss_ms": round(avg_miss, 2),
        "actual_cost_usd": round(actual_total_cost, 6),
        "uncached_baseline_cost_usd": round(uncached_baseline_cost, 6),
        "cost_saved_usd": round(cost_saved, 6),
        "cost_savings_pct": round(cost_savings_pct, 2),
        "by_category": by_category,
        "exact_cache_entries": await response_cache.size(),
        "semantic_cache_entries": await semantic_cache.size(),
    }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 72)
    print("100-QUERY GATEWAY CACHE BENCHMARK (EXACT + SEMANTIC)")
    print("=" * 72)
    print(f"Total Queries            : {total_queries}")
    print(f"Total Cached Hits        : {total_hits} ({hit_rate_pct:.1f}%)")
    print(f"  - Exact Cache Hits     : {exact_hits} ({summary['exact_hit_rate_pct']:.1f}%)")
    print(f"  - Semantic Cache Hits  : {semantic_hits} ({summary['semantic_hit_rate_pct']:.1f}%)")
    print(f"Cache Misses (LLM calls) : {misses}")
    print("-" * 72)
    print(f"Avg Latency (Overall)    : {avg_all:.2f} ms")
    print(f"Avg Latency (Exact Hit)  : {avg_exact:.2f} ms")
    print(f"Avg Latency (Semantic)   : {avg_sem:.2f} ms")
    print(f"Avg Latency (Cache Miss) : {avg_miss:.2f} ms")
    print("-" * 72)
    print(f"Uncached Baseline Cost   : ${uncached_baseline_cost:.6f}")
    print(f"Actual Cost (With Cache) : ${actual_total_cost:.6f}")
    print(f"Cost Saved               : ${cost_saved:.6f} ({cost_savings_pct:.1f}% savings)")
    print("-" * 72)
    print("Breakdown by Query Group:")
    for cat, stats in by_category.items():
        print(
            f"  {cat:<20} | total={stats['total']:<2} | exact={stats['exact_hit']:<2} | "
            f"semantic={stats['semantic_hit']:<2} | miss={stats['miss']:<2}"
        )
    print("=" * 72)


if __name__ == "__main__":
    asyncio.run(main())
