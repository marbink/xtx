#!/usr/bin/env python3
"""Realistic 6-turn sequential coding session benchmark against xtx serve.

Measures TTFT, prompt tokens, cache reuse, generated tokens, TG tok/s, and
speculative/suffix acceptance per turn and in aggregate using temperature=0.
"""
import hashlib
import json
import sys
import time
import urllib.request

TURNS = [
    (
        "Design a Rust struct `MetricsRing` that stores the last N latency samples in microseconds "
        "(u64) using a fixed-capacity `Vec<u64>`, with `new(cap)`, `push(val)`, `len()`, and `mean()`. "
        "Keep the code clean and self-contained."
    ),
    (
        "Now extend `MetricsRing` by adding `percentile(p: f64) -> Option<u64>` (nearest-rank) and "
        "`summary() -> MetricsSummary` returning `count`, `min`, `p50`, `p90`, `p99`, `max`, and `mean`. "
        "Show the full updated `MetricsRing` and `MetricsSummary` structs and impls."
    ),
    (
        "Add a `reset(&mut self)` method and a `merge(&mut self, other: &MetricsRing)` method to "
        "`MetricsRing`, preserving ring order when the merged count exceeds capacity. Show the updated code."
    ),
    (
        "Write a `#[cfg(test)] mod tests` suite for `MetricsRing` covering empty ring, wrap-around "
        "overwrite, exact `p50`/`p99` percentiles, `reset`, and `merge`."
    ),
    (
        "Add a lightweight `to_json(&self) -> String` method on `MetricsSummary` (without serde) "
        "formatting all fields cleanly, and add a unit test verifying the exact JSON string output."
    ),
    (
        "Refactor `MetricsRing` to support tracking a secondary error counter `errors: u64` with "
        "`record_error()` and include `errors` inside `MetricsSummary` and `to_json()`. Show the full final module."
    ),
]


def post_chat(base_url: str, messages: list[dict], max_tokens: int) -> dict:
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = []
    timings = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            if "timings" in ev and ev["timings"]:
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1e3
                    chunks.append(txt)
    wall_ms = (time.perf_counter() - t0) * 1e3
    return {
        "text": "".join(chunks),
        "ttft_ms": ttft_ms if ttft_ms is not None else wall_ms,
        "wall_ms": wall_ms,
        "timings": timings,
    }


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8099"
    out_json = sys.argv[2] if len(sys.argv) > 2 else None
    max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 256

    messages = [{"role": "system", "content": "You are a concise, precise Rust systems programmer."}]
    results = []
    tot_gen_n = 0
    tot_gen_ms = 0.0
    tot_prompt_n = 0
    tot_cache_n = 0
    tot_draft_n = 0
    tot_draft_acc = 0

    for idx, user_msg in enumerate(TURNS, 1):
        messages.append({"role": "user", "content": user_msg})
        r = post_chat(base_url, messages, max_tokens)
        messages.append({"role": "assistant", "content": r["text"]})
        tm = r["timings"]
        pn = int(tm.get("prompt_n", 0))
        cn = int(tm.get("cache_n", 0))
        gn = int(tm.get("predicted_n", 0))
        p_ms = float(tm.get("prompt_ms", 0.0))
        g_ms = float(tm.get("predicted_ms", 0.0))
        tg = float(tm.get("predicted_per_second", (1000.0 * gn / g_ms) if g_ms > 0 else 0.0))
        dn = int(tm.get("draft_n", 0))
        da = int(tm.get("draft_n_accepted", 0))
        acc = (100.0 * da / dn) if dn > 0 else 0.0

        tot_gen_n += gn
        tot_gen_ms += g_ms
        tot_prompt_n += pn
        tot_cache_n += cn
        tot_draft_n += dn
        tot_draft_acc += da

        row = {
            "turn": idx,
            "prompt_n": pn,
            "cache_n": cn,
            "prompt_ms": round(p_ms, 1),
            "ttft_ms": round(r["ttft_ms"], 1),
            "gen_n": gn,
            "gen_ms": round(g_ms, 1),
            "tg_tps": round(tg, 2),
            "draft_n": dn,
            "draft_acc": da,
            "draft_acc_pct": round(acc, 1),
            "sha256": hashlib.sha256(r["text"].encode("utf-8")).hexdigest()[:12],
        }
        results.append(row)
        print(
            f"turn {idx}: prompt={pn:4d} (reused={cn:4d}) ttft={r['ttft_ms']:6.1f}ms | "
            f"gen={gn:3d} tok in {g_ms:6.1f}ms -> {tg:6.1f} tok/s | acc={da}/{dn} ({acc:4.1f}%)"
        )

    stats = {}
    try:
        stats = get_json(f"{base_url}/stats.json")
    except Exception:
        pass

    agg_tg = (1000.0 * tot_gen_n / tot_gen_ms) if tot_gen_ms > 0 else 0.0
    agg_acc = (100.0 * tot_draft_acc / tot_draft_n) if tot_draft_n > 0 else 0.0
    summary = {
        "turns": results,
        "total_prompt_n": tot_prompt_n,
        "total_cache_n": tot_cache_n,
        "total_gen_n": tot_gen_n,
        "total_gen_ms": round(tot_gen_ms, 1),
        "agg_tg_tps": round(agg_tg, 2),
        "total_draft_n": tot_draft_n,
        "total_draft_acc": tot_draft_acc,
        "agg_draft_acc_pct": round(agg_acc, 1),
        "stats_spec": stats.get("spec") if isinstance(stats, dict) else None,
        "stats_memory": stats.get("memory") if isinstance(stats, dict) else None,
    }
    print(
        f"MULTITURN AGGREGATE: gen={tot_gen_n} tok in {tot_gen_ms:.1f}ms -> {agg_tg:.1f} tok/s | "
        f"reused={tot_cache_n}/{tot_prompt_n + tot_cache_n} prompt tok | draft acc={tot_draft_acc}/{tot_draft_n} ({agg_acc:.1f}%)"
    )
    if out_json:
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
