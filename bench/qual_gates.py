#!/usr/bin/env python3
"""Qualification gates for Muse-Glimmer-1.5-30B ROCm/HIP server:
1. Chat & reasoning coherence (separated reasoning_content + exact math answer)
2. OpenAI tool-call round-trip (tool_calls -> tool result -> final answer)
3. Greedy determinism (2 identical temp=0.0 runs produce identical SHA-256)
4. Optional vision gate (--image PATH to verify --mmproj)
5. Optional long-context needle retrieval gate (--long-words 105000 ≈ 110K tokens)
"""
import argparse
import base64
import hashlib
import json
import mimetypes
import random
import string
import sys
import time
import urllib.request

WORDS = (
    "river stone paper cloud engine garden silver market winter orange signal harbor violet "
    "candle forest mirror thunder copper meadow lantern"
).split()


def post(base: str, body: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def make_needle_doc(n_words: int, seed: int = 7, needles: int = 3) -> tuple[str, list[str]]:
    rng = random.Random(seed)
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {c}. ")
    q = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return f"[doc {seed}-{time.time_ns()}] " + " ".join(words) + q, codes


def main() -> int:
    ap = argparse.ArgumentParser(description="Run qualification gates against a live llama-server.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--image", default="", help="Optional path to an image file to test --mmproj vision")
    ap.add_argument("--long-words", type=int, default=0, help="Word count for needle gate (e.g. 105000 ≈ 110K tokens)")
    args = ap.parse_args()

    results = {}

    # 1. Chat & reasoning gate
    d = post(args.base_url, {
        "model": args.model,
        "messages": [{"role": "user", "content": "If a train travels 180 km in 2 hours and then 120 km in 1.5 hours, what is its average speed? Give the exact number rounded to 2 decimals."}],
        "max_tokens": 512,
        "temperature": 0.0,
        "reasoning_effort": "medium",
    })
    msg = d["choices"][0]["message"]
    ans = msg.get("content") or ""
    rc = msg.get("reasoning_content") or ""
    ok_chat = ("85.71" in ans) and len(rc) > 10
    results["chat_reasoning"] = {"ok": ok_chat, "reasoning_chars": len(rc), "answer_preview": ans[:120]}
    print(f"[GATE 1] chat_reasoning: {'PASS' if ok_chat else 'FAIL'} (rc={len(rc)} chars, ans={ans[:80]!r})", flush=True)

    # 2. Tool-call round-trip gate
    tools = [{
        "type": "function",
        "function": {
            "name": "get_gpu_temp",
            "description": "Return current GPU edge temperature in Celsius for a given GPU name.",
            "parameters": {
                "type": "object",
                "properties": {"gpu": {"type": "string"}},
                "required": ["gpu"],
            },
        },
    }]
    d1 = post(args.base_url, {
        "model": args.model,
        "messages": [{"role": "user", "content": "What is the current temperature of the R9700 GPU? Use the get_gpu_temp tool."}],
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "low",
    })
    m1 = d1["choices"][0]["message"]
    tcs = m1.get("tool_calls") or []
    ok_tc1 = len(tcs) >= 1 and tcs[0]["function"]["name"] == "get_gpu_temp"
    ok_tc2 = False
    ans2 = ""
    if ok_tc1:
        tc = tcs[0]
        tc_args = json.loads(tc["function"]["arguments"])
        d2 = post(args.base_url, {
            "model": args.model,
            "messages": [
                {"role": "user", "content": "What is the current temperature of the R9700 GPU? Use the get_gpu_temp tool."},
                m1,
                {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps({"gpu": tc_args.get("gpu", "R9700"), "temp_c": 49})},
            ],
            "tools": tools,
            "max_tokens": 256,
            "temperature": 0.0,
            "reasoning_effort": "low",
        })
        ans2 = d2["choices"][0]["message"].get("content") or ""
        ok_tc2 = "49" in ans2
    ok_tool = ok_tc1 and ok_tc2
    results["tool_roundtrip"] = {"ok": ok_tool, "tool_calls": tcs, "final_answer": ans2[:120]}
    print(f"[GATE 2] tool_roundtrip: {'PASS' if ok_tool else 'FAIL'} (tc1={ok_tc1}, ans2={ans2[:80]!r})", flush=True)

    # 3. Greedy determinism gate
    def greedy_hash() -> tuple[str, int]:
        dg = post(args.base_url, {
            "model": args.model,
            "messages": [{"role": "user", "content": "Write a concise Python quicksort implementation."}],
            "max_tokens": 256,
            "temperature": 0.0,
            "reasoning_effort": "low",
        })
        m = dg["choices"][0]["message"]
        txt = (m.get("reasoning_content") or "") + "|" + (m.get("content") or "")
        return hashlib.sha256(txt.encode()).hexdigest()[:16], len(txt)

    h1, l1 = greedy_hash()
    h2, l2 = greedy_hash()
    ok_det = (h1 == h2) and l1 > 50
    results["greedy_determinism"] = {"ok": ok_det, "h1": h1, "h2": h2, "chars": l1}
    print(f"[GATE 3] greedy_det:     {'PASS' if ok_det else 'FAIL'} ({h1} == {h2}, {l1} chars)", flush=True)

    # 4. Optional vision gate (--mmproj)
    if args.image:
        mime = mimetypes.guess_type(args.image)[0] or "image/jpeg"
        with open(args.image, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        dv = post(args.base_url, {
            "model": args.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Briefly describe what you see in this image in one sentence."},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }],
            "max_tokens": 256,
            "temperature": 0.0,
            "reasoning_effort": "low",
        })
        vis_ans = (dv["choices"][0]["message"].get("content") or "").strip()
        ok_vis = len(vis_ans) > 15
        results["vision"] = {"ok": ok_vis, "answer": vis_ans[:180]}
        print(f"[GATE 4] vision:         {'PASS' if ok_vis else 'FAIL'} (ans={vis_ans[:100]!r})", flush=True)

    # 5. Optional long-context needle retrieval gate
    if args.long_words > 0:
        prompt, codes = make_needle_doc(args.long_words, seed=7, needles=3)
        t0 = time.monotonic()
        dl = post(args.base_url, {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024,
            "temperature": 0.0,
            "reasoning_effort": "low",
        }, timeout=900)
        wall_s = round(time.monotonic() - t0, 1)
        lm = dl["choices"][0]["message"]
        lans = lm.get("content") or ""
        found = sum(c in lans for c in codes)
        pt = dl.get("usage", {}).get("prompt_tokens")
        ok_long = found == len(codes)
        results["long_context_needle"] = {
            "ok": ok_long,
            "prompt_tokens": pt,
            "found": f"{found}/{len(codes)}",
            "wall_s": wall_s,
            "answer": lans[:120],
        }
        print(
            f"[GATE 5] long_needle:    {'PASS' if ok_long else 'FAIL'} "
            f"(pt={pt}, found={found}/{len(codes)}, wall={wall_s}s)",
            flush=True,
        )

    all_ok = all(v["ok"] for v in results.values())
    print(json.dumps({"all_ok": all_ok, "results": results}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
