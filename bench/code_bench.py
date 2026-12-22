#!/usr/bin/env python3
"""Fixed 6-prompt coding & step-latency benchmark for Muse-Glimmer-1.5-30B.
Measures median code tok/s, median ms/step, median mean_len, and greedy output hashes.

Usage:
  python3 bench/code_bench.py [BASE_URL] [MODEL] [MAX_TOKENS]
"""
import hashlib
import json
import statistics
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "muse-glimmer-1.5-30b"
MAX_TOK = int(sys.argv[3]) if len(sys.argv) > 3 else 1024

CODE_PROMPTS = [
    "Write a complete, well-structured Python module implementing a thread-safe LRU cache with TTL expiration, hit/miss stats, and a pytest test suite. Output code directly.",
    "Write a complete Rust implementation of a lock-free ring buffer (SPSC) using std::sync::atomic with clear safety comments and unit tests. Output code directly.",
    "Write a complete TypeScript implementation of a recursive descent JSON parser with line/column error reporting and unit tests. Output code directly.",
    "Write a complete C++20 implementation of an open-addressing Robin Hood hash map with insert, find, erase, rehash, and unit tests. Output code directly.",
    "Write a complete Go HTTP server implementing a token-bucket rate limiter middleware per IP with graceful shutdown and table-driven tests. Output code directly.",
    "Write a complete SQL schema and Python sqlite3 repository layer for a double-entry accounting ledger with atomic transfers, balance checks, and unit tests. Output code directly.",
]


def run_one(prompt: str) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOK,
        "temperature": 0.0,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        BASE.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read())
    wall = time.monotonic() - t0
    t = d.get("timings", {})
    msg = (d.get("choices") or [{}])[0].get("message", {})
    text = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
    n = t.get("predicted_n", 0)
    acc = t.get("draft_n_accepted", 0)
    steps = max(1, n - acc)
    tps = t.get("predicted_per_second", 0.0)
    ms_step = t.get("predicted_ms", 0.0) / steps
    mean_len = n / steps
    h = hashlib.sha256(text.encode()).hexdigest()[:12]
    return {
        "toks": n,
        "tps": round(tps, 2),
        "ms_step": round(ms_step, 2),
        "mean_len": round(mean_len, 2),
        "draft_n": t.get("draft_n", 0),
        "acc": acc,
        "wall_s": round(wall, 2),
        "hash": h,
    }


def main() -> int:
    # Warmup (also absorbs one-time rocBLAS Tensile init when --no-warmup is used)
    run_one("Write a 5-line Python function to reverse a string.")

    rows = []
    for i, p in enumerate(CODE_PROMPTS):
        r = run_one(p)
        rows.append(r)
        print(
            f"  [{i+1}/6] tok/s={r['tps']:6.2f}  ms/step={r['ms_step']:5.2f}  "
            f"mean_len={r['mean_len']:4.2f}  toks={r['toks']:4d}  hash={r['hash']}",
            flush=True,
        )

    summary = {
        "c1_code_median": round(statistics.median(r["tps"] for r in rows), 2),
        "c1_code_max": round(max(r["tps"] for r in rows), 2),
        "ms_step_median": round(statistics.median(r["ms_step"] for r in rows), 2),
        "mean_len_median": round(statistics.median(r["mean_len"] for r in rows), 2),
        "hashes": [r["hash"] for r in rows],
        "rows": rows,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
