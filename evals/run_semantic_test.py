"""Run 50-query semantic cache edge-case evaluation against real fastembed embeddings."""

import asyncio
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.cache import SemanticCache

TEST_FILE = ROOT_DIR / "semantictest.txt"


def parse_test_file(path: Path) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    seeds: List[Dict[str, str]] = []
    tests: List[Dict[str, str]] = []

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        kind = parts[0]
        if kind == "SEED":
            seeds.append({
                "model": parts[1],
                "system_prompt": parts[2],
                "prompt": parts[3],
            })
        elif kind == "TEST":
            tests.append({
                "id": parts[1],
                "category": parts[2],
                "expected": parts[3],
                "model": parts[4],
                "system_prompt": parts[5],
                "query": parts[6],
            })
    return seeds, tests


async def main() -> None:
    seeds, tests = parse_test_file(TEST_FILE)
    cache = SemanticCache(threshold=0.90, max_entries=100, ttl_seconds=3600)

    print(f"Loading real embedding model ({cache.embedding_model}) and seeding {len(seeds)} anchors...")
    t0 = time.perf_counter()
    for i, seed in enumerate(seeds, 1):
        await cache.set(
            prompt=seed["prompt"],
            model=seed["model"],
            data={"answer": f"Seed response #{i} for: {seed['prompt']}"},
            system_prompt=seed["system_prompt"],
        )
    seed_ms = (time.perf_counter() - t0) * 1000
    print(f"Seeded {await cache.size()} entries in {seed_ms:.1f} ms (threshold={cache.threshold}).\n")

    header = f"{'ID':<4} | {'Category':<23} | {'Exp':<4} | {'Act':<4} | {'Sim':>6} | {'ms':>6} | {'OK':<4} | Query"
    print(header)
    print("-" * 115)

    correct = 0
    fp = 0
    fn = 0
    latencies: List[float] = []

    for item in tests:
        start = time.perf_counter()
        hit_data, sim = await cache.get(
            prompt=item["query"],
            model=item["model"],
            system_prompt=item["system_prompt"],
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        actual = "HIT" if hit_data is not None else "MISS"
        ok = actual == item["expected"]
        if ok:
            correct += 1
        elif actual == "HIT" and item["expected"] == "MISS":
            fp += 1
        elif actual == "MISS" and item["expected"] == "HIT":
            fn += 1

        status = "PASS" if ok else "FAIL"
        q_preview = item["query"][:42] + ("..." if len(item["query"]) > 42 else "")
        print(
            f"{item['id']:<4} | {item['category']:<23} | {item['expected']:<4} | {actual:<4} | "
            f"{sim:>6.3f} | {elapsed_ms:>6.1f} | {status:<4} | {q_preview}"
        )

    total = len(tests)
    avg_ms = sum(latencies) / total if total else 0.0
    print("\n" + "=" * 75)
    print(f"Total Edge-Case Queries : {total}")
    print(f"Correct Predictions     : {correct}/{total} ({(correct / total) * 100:.1f}%)")
    print(f"False Positives (FP)    : {fp} (dangerous wrong cache hits)")
    print(f"False Negatives (FN)    : {fn} (missed paraphrases)")
    print(f"Avg Lookup Latency      : {avg_ms:.2f} ms")
    print("=" * 75)


if __name__ == "__main__":
    asyncio.run(main())
