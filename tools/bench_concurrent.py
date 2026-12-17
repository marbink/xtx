#!/usr/bin/env python3
"""M0 zero-regression and concurrent streaming parity benchmark for xtx serve.

Measures deterministic single-user (S=1) golden outputs and speeds, then launches
concurrent S=2 and S=3 streaming workloads over OpenAI /v1/chat/completions to
verify 100% output parity (canonicalized content, reasoning_content, and
tool_calls), latency jitter (TTFT, ITL p50/p95/max), cancellation safety, and
post-run slot/VRAM cleanup.
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return float(s[f] + (s[c] - s[f]) * (k - f))


def load_or_build_corpus(path: str, min_bytes: int = 200_000) -> str:
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            txt = fh.read()
        if len(txt) >= min_bytes:
            return txt
    # Deterministic self-contained fallback if unique_src.txt is absent
    chunks = []
    idx = 0
    while sum(len(c) for c in chunks) < max(min_bytes, 600_000):
        h = hashlib.sha256(f"xtx-corpus-{idx}".encode()).hexdigest()
        chunks.append(
            f"// section {idx:05d} tag={h[:12]}\n"
            f"fn block_{idx:05d}(input_{idx % 17}: u64, scale_{idx % 13}: f32) -> u64 {{\n"
            f"    let acc = input_{idx % 17}.wrapping_mul(0x{h[:8]}_u64) ^ {idx};\n"
            f"    acc.rotate_left({(idx % 29) + 1})\n"
            f"}}\n"
        )
        idx += 1
    return "".join(chunks)


def slice_text(corpus: str, byte_start: int, byte_len: int) -> str:
    raw = corpus.encode("utf-8", errors="replace")
    n = len(raw)
    if n == 0:
        return ""
    if byte_len >= n:
        return raw.decode("utf-8", errors="replace")
    start = byte_start % max(1, n - byte_len)
    return raw[start:start + byte_len].decode("utf-8", errors="ignore")


def first_diff_info(a: str, b: str) -> dict:
    n = min(len(a), len(b))
    diff_at = n
    for i in range(n):
        if a[i] != b[i]:
            diff_at = i
            break
    lo = max(0, diff_at - 24)
    return {
        "first_diff_char": diff_at,
        "len_expected": len(a),
        "len_got": len(b),
        "expected_ctx": a[lo:diff_at + 48],
        "got_ctx": b[lo:diff_at + 48],
    }


def stream_chat(
    base_url: str,
    model: str,
    spec: dict,
    cancel_after_chunks: int | None = None,
    timeout: float = 300.0,
) -> dict:
    payload = {
        "model": model,
        "messages": spec["messages"],
        "temperature": spec.get("temperature", 0.0),
        "max_tokens": spec["max_tokens"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if "top_p" in spec:
        payload["top_p"] = spec["top_p"]
    if "seed" in spec:
        payload["seed"] = spec["seed"]
    if "tools" in spec:
        payload["tools"] = spec["tools"]
        payload["tool_choice"] = spec.get("tool_choice", "auto")
    if "enable_thinking" in spec:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(spec["enable_thinking"])}

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    ttft_ms = None
    last_tok_t = None
    itls: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tools_acc: dict[int, dict] = {}
    timings: dict = {}
    usage: dict = {}
    http_status = 0
    error = None
    cancelled = False
    data_chunks = 0
    finish_reason = None

    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        http_status = resp.status
        try:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_chunks += 1
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                if cancel_after_chunks is not None and data_chunks >= cancel_after_chunks:
                    cancelled = True
                    resp.close()
                    break
                ev = json.loads(data_str)
                if ev.get("timings"):
                    timings = ev["timings"]
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    got_tok = False
                    rc = delta.get("reasoning_content")
                    if isinstance(rc, str) and rc:
                        reasoning_parts.append(rc)
                        got_tok = True
                    ct = delta.get("content")
                    if isinstance(ct, str) and ct:
                        content_parts.append(ct)
                        got_tok = True
                    tcs = delta.get("tool_calls")
                    if isinstance(tcs, list) and tcs:
                        for tc in tcs:
                            idx = int(tc.get("index", 0))
                            ent = tools_acc.setdefault(idx, {"name": "", "args": []})
                            fn = tc.get("function") or {}
                            if isinstance(fn.get("name"), str) and fn["name"]:
                                ent["name"] = fn["name"]
                            if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                                ent["args"].append(fn["arguments"])
                        got_tok = True
                    if got_tok:
                        now = time.perf_counter()
                        if ttft_ms is None:
                            ttft_ms = (now - t0) * 1e3
                        elif last_tok_t is not None:
                            itls.append((now - last_tok_t) * 1e3)
                        last_tok_t = now
        finally:
            try:
                resp.close()
            except Exception:
                pass
    except urllib.error.HTTPError as e:
        http_status = e.code
        try:
            error = e.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            error = str(e)
    except Exception as e:
        if not cancelled:
            error = str(e)

    wall_ms = (time.perf_counter() - t0) * 1e3
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    # Canonicalize tool calls WITHOUT random per-call tool_call["id"]
    tools_canon = [
        [ent["name"], "".join(ent["args"])]
        for _, ent in sorted(tools_acc.items(), key=lambda kv: kv[0])
    ]

    valid_tool_json = True
    for name, arg_str in tools_canon:
        if not name:
            valid_tool_json = False
            break
        try:
            json.loads(arg_str)
        except Exception:
            valid_tool_json = False
            break

    canon_all = json.dumps(
        {"content": content, "reasoning": reasoning, "tools": tools_canon},
        sort_keys=True,
        ensure_ascii=False,
    )
    sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()
    tools_json = json.dumps(tools_canon, ensure_ascii=False)

    gn = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    g_ms = float(timings.get("predicted_ms") or 0.0)
    tg_tps = float(
        timings.get("predicted_per_second")
        or ((1000.0 * gn / g_ms) if g_ms > 0 else ((1000.0 * gn / wall_ms) if wall_ms > 0 and gn > 0 else 0.0))
    )
    pn = int(timings.get("prompt_n") or 0)
    cn = int(timings.get("cache_n") or 0)
    p_ms = float(timings.get("prompt_ms") or 0.0)

    preview_src = content or reasoning or tools_json
    return {
        "http_status": http_status,
        "error": error,
        "cancelled": cancelled,
        "data_chunks": data_chunks,
        "finish_reason": finish_reason,
        "ttft_ms": round(ttft_ms if ttft_ms is not None else wall_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "itl_p50_ms": round(percentile(itls, 50.0), 2),
        "itl_p95_ms": round(percentile(itls, 95.0), 2),
        "itl_max_ms": round(max(itls) if itls else 0.0, 2),
        "prompt_n": pn,
        "cache_n": cn,
        "prompt_ms": round(p_ms, 2),
        "gen_n": gn,
        "gen_ms": round(g_ms, 2),
        "tg_tps": round(tg_tps, 2),
        "draft_n": int(timings.get("draft_n") or 0),
        "draft_n_accepted": int(timings.get("draft_n_accepted") or 0),
        "valid_tool_json": valid_tool_json,
        "tool_count": len(tools_canon),
        "len_content": len(content),
        "len_reasoning": len(reasoning),
        "sha256_content": sha(content),
        "sha256_reasoning": sha(reasoning),
        "sha256_tools": sha(tools_json),
        "sha256_all": sha(canon_all),
        "preview": preview_src[:200],
        "_canonical": canon_all,
    }


def build_specs(corpus: str, max_tokens: int) -> dict[str, dict]:
    tools_schema = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a range of lines from a workspace file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path"},
                        "offset": {"type": "integer", "description": "Start line (1-based)"},
                        "limit": {"type": "integer", "description": "Max lines to read"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_code",
                "description": "Search code matching a pattern under a directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Regex pattern"},
                        "path": {"type": "string", "description": "Directory path"},
                    },
                    "required": ["pattern"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Execute a shell command in the project root.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Command line"},
                    },
                    "required": ["command"],
                },
            },
        },
    ]

    shared_ctx = slice_text(corpus, 0, 16_384)
    long16k_ctx = slice_text(corpus, 32_768, 65_536)

    return {
        "s1_prose": {
            "messages": [{"role": "user", "content": (
                "Explain concisely how paged KV caches prevent fragmentation in LLM serving, "
                "why physical page alignment with attention kernel vector tiles matters on RDNA3 GPUs, "
                "and how Copy-on-Write prefix sharing avoids duplicate memory."
            )}],
            "temperature": 0.0,
            "enable_thinking": False,
            "max_tokens": max_tokens,
        },
        "s1_code": {
            "messages": [{"role": "user", "content": (
                "Write a self-contained Rust struct `PageAllocator` with `new(n_pages: usize)`, "
                "`alloc(&mut self) -> Option<u32>`, `retain(&mut self, page: u32)`, and "
                "`release(&mut self, page: u32)` using a free-list stack and `Vec<u16>` refcounts. "
                "Include brief unit tests."
            )}],
            "temperature": 0.0,
            "enable_thinking": False,
            "max_tokens": max_tokens,
        },
        "s1_reason": {
            "messages": [{"role": "user", "content": (
                "A GPU has 24560 MB VRAM. Fixed model weights and scratch use 17097 MB, and each "
                "active request uses 75.6 MB state plus 1.096 MB per 64-token KV page. Compute step by step "
                "how many 64-token pages fit alongside 3 active requests while leaving 2200 MB free, "
                "and how many total tokens that supports."
            )}],
            "temperature": 0.0,
            "enable_thinking": False,
            "max_tokens": max_tokens,
        },
        "s1_json": {
            "messages": [{"role": "user", "content": (
                "Return valid JSON only (no markdown code fences) representing a scheduler configuration "
                "with keys `max_slots`, `page_tokens`, `prefill_chunk`, `cache_ram_mb`, `kv_format`, and "
                "`preemption_policy`, populated with sensible production defaults for a 24 GB GPU."
            )}],
            "temperature": 0.0,
            "enable_thinking": False,
            "max_tokens": max_tokens,
        },
        "s1_think_code": {
            "messages": [{"role": "user", "content": (
                "Write a concise Python function `merge_intervals(intervals)` that merges overlapping "
                "[start, end] integer intervals in O(n log n) time and handles empty input."
            )}],
            "temperature": 0.0,
            "enable_thinking": True,
            "max_tokens": max(384, max_tokens),
        },
        "s1_seeded": {
            "messages": [{"role": "user", "content": (
                "Summarize the trade-offs between throughput-oriented continuous batching and "
                "latency-oriented speculative decoding on single-GPU inference servers."
            )}],
            "temperature": 0.7,
            "top_p": 0.95,
            "seed": 42,
            "enable_thinking": False,
            "max_tokens": 192,
        },
        "s1_tools": {
            "messages": [
                {"role": "system", "content": "You are a coding assistant. Always call the most direct tool."},
                {"role": "user", "content": "Use the `read_file` tool to inspect `src/q4model.rs` starting at offset 308 with limit 90."},
            ],
            "tools": tools_schema,
            "tool_choice": "auto",
            "temperature": 0.0,
            "enable_thinking": False,
            "max_tokens": 256,
            "expect_tools": True,
        },
        "s1_long16k": {
            "messages": [
                {"role": "system", "content": "Reference repository excerpt:\n" + long16k_ctx},
                {"role": "user", "content": (
                    "Based strictly on the excerpt above, list the key components and buffer responsibilities "
                    "in five short numbered bullet points."
                )},
            ],
            "temperature": 0.0,
            "enable_thinking": False,
            "max_tokens": 128,
        },
        "s1_shared_q1": {
            "messages": [
                {"role": "system", "content": "Shared context document:\n" + shared_ctx},
                {"role": "user", "content": "Identify the primary data structures described in this shared context in 4 bullet points."},
            ],
            "temperature": 0.0,
            "enable_thinking": False,
            "max_tokens": 192,
        },
        "s1_shared_q2": {
            "messages": [
                {"role": "system", "content": "Shared context document:\n" + shared_ctx},
                {"role": "user", "content": "Explain the main performance invariants implied by this shared context in 4 bullet points."},
            ],
            "temperature": 0.0,
            "enable_thinking": False,
            "max_tokens": 192,
        },
        "s1_shared_q3": {
            "messages": [
                {"role": "system", "content": "Shared context document:\n" + shared_ctx},
                {"role": "user", "content": "Write a concise verification checklist derived from this shared context in 4 bullet points."},
            ],
            "temperature": 0.0,
            "enable_thinking": False,
            "max_tokens": 192,
        },
    }


def get_json(url: str, timeout: float = 15.0) -> tuple[int, dict | list | None]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception:
        return 0, None


def warm_shared_prefix(base_url: str, model: str, shared_system: str, label: str) -> None:
    """Prime the exact shared system prefix + <|im_start|>user boundary as a branch anchor."""
    for user_msg in ("Alpha warmup: reply OK.", "Zeta warmup: reply OK."):
        res = stream_chat(base_url, model, {
            "messages": [
                {"role": "system", "content": shared_system},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "enable_thinking": False,
            "max_tokens": 1,
        })
        if res.get("http_status") != 200 or res.get("error"):
            raise RuntimeError(f"warm_shared_prefix ({label}) failed: {res.get('http_status')} {res.get('error')}")


def run_concurrent_scenario(
    name: str,
    streams: list[tuple[str, dict, int | None]],
    single_refs: dict[str, dict],
    base_url: str,
    model: str,
) -> dict:
    barrier = threading.Barrier(len(streams))
    results: list[dict | None] = [None] * len(streams)

    def worker(idx: int, ref_id: str, spec: dict, cancel_n: int | None):
        barrier.wait()
        res = stream_chat(base_url, model, spec, cancel_after_chunks=cancel_n)
        res["ref_id"] = ref_id
        results[idx] = res

    threads = [
        threading.Thread(target=worker, args=(i, ref_id, spec, cancel_n), daemon=True)
        for i, (ref_id, spec, cancel_n) in enumerate(streams)
    ]
    t0 = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall_ms = (time.perf_counter() - t0) * 1e3

    stream_rows = []
    mismatches = []
    agg_gen = 0
    per_tg = []
    per_ttft = []
    per_itl95 = []
    parity_ok = True

    for i, res in enumerate(results):
        assert res is not None
        ref_id = res.pop("ref_id")
        got_canon = res.pop("_canonical", "")
        cancel_n = streams[i][2]
        expect_tools = bool(streams[i][1].get("expect_tools", False))
        ref = single_refs.get(ref_id)

        agg_gen += res["gen_n"]
        if not res["cancelled"]:
            if res["tg_tps"] > 0:
                per_tg.append(res["tg_tps"])
            per_ttft.append(res["ttft_ms"])
            per_itl95.append(res["itl_p95_ms"])

            stream_ok = res["http_status"] == 200 and res["error"] is None and res["valid_tool_json"]
            if expect_tools and res["tool_count"] == 0:
                stream_ok = False
                mismatches.append({"stream": i, "ref_id": ref_id, "reason": "expected tool call, got 0"})
            if ref is not None:
                if res["sha256_all"] != ref["sha256_all"]:
                    stream_ok = False
                    diff = first_diff_info(ref.get("_canonical", ""), got_canon)
                    diff.update({
                        "stream": i,
                        "ref_id": ref_id,
                        "reason": "sha256_all mismatch",
                        "expected_sha256": ref["sha256_all"],
                        "got_sha256": res["sha256_all"],
                    })
                    mismatches.append(diff)
            if not stream_ok:
                if res["http_status"] != 200 or res["error"] is not None or not res["valid_tool_json"]:
                    mismatches.append({
                        "stream": i,
                        "ref_id": ref_id,
                        "reason": f"http={res['http_status']} valid_tool_json={res['valid_tool_json']} err={res['error']}",
                    })
                parity_ok = False
        else:
            # Cancelled stream must at least have received chunks cleanly before close
            if res["http_status"] not in (0, 200) or (not res["cancelled"] and res["error"]):
                parity_ok = False
                mismatches.append({
                    "stream": i,
                    "ref_id": ref_id,
                    "reason": f"cancel failure: status={res['http_status']} err={res['error']}",
                })

        res["ref_id"] = ref_id
        res["matched_ref"] = (res["sha256_all"] == ref["sha256_all"]) if (not res["cancelled"] and ref is not None) else None
        res["expected_cancel_chunks"] = cancel_n
        stream_rows.append(res)

    return {
        "name": name,
        "concurrency": len(streams),
        "wall_ms": round(wall_ms, 2),
        "agg_gen_tokens": agg_gen,
        "agg_wall_tg_tps": round(1000.0 * agg_gen / wall_ms, 2) if wall_ms > 0 else 0.0,
        "per_stream_tg_tps": {
            "values": per_tg,
            "mean": round(statistics.mean(per_tg), 2) if per_tg else 0.0,
        },
        "per_stream_ttft_ms": {
            "values": per_ttft,
            "mean": round(statistics.mean(per_ttft), 2) if per_ttft else 0.0,
            "max": round(max(per_ttft), 2) if per_ttft else 0.0,
        },
        "per_stream_itl_p95_ms": {
            "values": per_itl95,
            "max": round(max(per_itl95), 2) if per_itl95 else 0.0,
        },
        "parity_ok": parity_ok,
        "mismatches": mismatches,
        "streams": stream_rows,
    }


def main():
    ap = argparse.ArgumentParser(description="xtx single-user parity + concurrent benchmark harness")
    ap.add_argument("--url", default="http://127.0.0.1:8099", help="xtx serve base URL")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--corpus", default="out/bench_data/unique_src.txt", help="Corpus text file path")
    ap.add_argument("--model", default="qwen4-35b-a3b", help="Model name in request payload")
    ap.add_argument("--max-tokens", type=int, default=256, help="Default max_tokens for short prompts")
    ap.add_argument("--skip-concurrent", action="store_true", help="Run single_user golden baseline only")
    ap.add_argument("--stress-swap", action="store_true", help="Include 3x180KB KV pressure stress scenario (M4)")
    args = ap.parse_args()

    corpus = load_or_build_corpus(args.corpus)
    specs = build_specs(corpus, args.max_tokens)

    # 1. Single-user (S=1) golden reference
    print(f"=== [single_user] 11 deterministic streaming probes vs {args.url} ===")
    single_user_out: dict[str, dict] = {}
    single_user_mem: dict[str, dict] = {}
    tgs, ttfts = [], []
    all_ok = True

    shared_system = specs["s1_shared_q1"]["messages"][0]["content"]
    for pid, spec in specs.items():
        if pid == "s1_shared_q1":
            warm_shared_prefix(args.url, args.model, shared_system, "single")
        res = stream_chat(args.url, args.model, spec)
        single_user_mem[pid] = dict(res)
        row = dict(res)
        row.pop("_canonical", None)
        ok = (row["http_status"] == 200 and row["error"] is None and row["valid_tool_json"])
        if spec.get("expect_tools") and row["tool_count"] == 0:
            ok = False
        all_ok = all_ok and ok
        if row["tg_tps"] > 0:
            tgs.append(row["tg_tps"])
        ttfts.append(row["ttft_ms"])
        single_user_out[pid] = row
        print(
            f"  {pid:15s}: ok={ok} status={row['http_status']} ttft={row['ttft_ms']:6.1f}ms "
            f"gen={row['gen_n']:3d} tg={row['tg_tps']:6.1f} tok/s itl_p95={row['itl_p95_ms']:5.2f}ms "
            f"sha={row['sha256_all'][:12]}"
        )

    single_summary = {
        "mean_tg_tps": round(statistics.mean(tgs), 2) if tgs else 0.0,
        "mean_ttft_ms": round(statistics.mean(ttfts), 2) if ttfts else 0.0,
        "all_ok": all_ok,
    }
    print(
        f"SINGLE SUMMARY: mean_tg={single_summary['mean_tg_tps']:.1f} tok/s, "
        f"mean_ttft={single_summary['mean_ttft_ms']:.1f} ms, all_ok={all_ok}"
    )

    # 2. Concurrent scenarios
    concurrent_out: dict[str, dict] = {}
    if not args.skip_concurrent:
        scenarios: list[tuple[str, list[tuple[str, dict, int | None]]]] = [
            ("c1_s2_short", [("s1_code", specs["s1_code"], None), ("s1_prose", specs["s1_prose"], None)]),
            ("c2_s3_short", [("s1_code", specs["s1_code"], None), ("s1_prose", specs["s1_prose"], None), ("s1_reason", specs["s1_reason"], None)]),
            ("c3_s3_shared_prefix", [("s1_shared_q1", specs["s1_shared_q1"], None), ("s1_shared_q2", specs["s1_shared_q2"], None), ("s1_shared_q3", specs["s1_shared_q3"], None)]),
            ("c4_s3_mixed_long_short", [("s1_long16k", specs["s1_long16k"], None), ("s1_prose", specs["s1_prose"], None), ("s1_json", specs["s1_json"], None)]),
            ("c5_s3_tools_cancel", [("s1_tools", specs["s1_tools"], None), ("s1_tools", specs["s1_tools"], None), ("s1_code", specs["s1_code"], 15)]),
        ]
        if args.stress_swap:
            swap_streams = []
            for k in range(3):
                slice_k = slice_text(corpus, 50_000 + k * 230_000, 204_800)
                sp = {
                    "messages": [
                        {"role": "system", "content": f"Swap pressure block {k}:\n{slice_k}"},
                        {"role": "user", "content": f"Summarize key technical points of block {k} in 3 short lines."},
                    ],
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "max_tokens": 128,
                }
                swap_streams.append((f"swap_{k}", sp, None))
            scenarios.append(("c6_s3_stress_swap", swap_streams))

        print(f"\n=== [concurrent] {len(scenarios)} scenarios ===")
        for sc_name, streams in scenarios:
            if sc_name == "c3_s3_shared_prefix":
                warm_shared_prefix(args.url, args.model, shared_system, sc_name)
            res = run_concurrent_scenario(sc_name, streams, single_user_mem, args.url, args.model)
            concurrent_out[sc_name] = res
            print(
                f"  {sc_name:22s}: S={res['concurrency']} agg_wall={res['agg_wall_tg_tps']:6.1f} tok/s "
                f"per_mean={res['per_stream_tg_tps']['mean']:6.1f} ttft_max={res['per_stream_ttft_ms']['max']:7.1f}ms "
                f"itl_p95_max={res['per_stream_itl_p95_ms']['max']:6.2f}ms parity={res['parity_ok']}"
            )
            if res["mismatches"]:
                print(f"    MISMATCHES: {json.dumps(res['mismatches'], ensure_ascii=False)[:300]}")

    # 3. Post-run health, slot drain, and leak check (poll up to 3.0s)
    stats_json = {}
    deadline = time.monotonic() + 3.0
    while True:
        st_code, st_data = get_json(f"{args.url.rstrip('/')}/stats.json")
        if st_code == 200 and isinstance(st_data, dict):
            stats_json = st_data
            srv = st_data.get("server") or {}
            if not srv.get("busy", False) and int(srv.get("queued", 0)) == 0:
                break
        if time.monotonic() >= deadline:
            break
        time.sleep(0.1)

    h_code, h_data = get_json(f"{args.url.rstrip('/')}/health")
    sl_code, sl_data = get_json(f"{args.url.rstrip('/')}/slots")
    eng = stats_json.get("engine") or {}
    srv = stats_json.get("server") or {}

    post_check = {
        "health_status": h_code,
        "health": h_data,
        "slots_status": sl_code,
        "slots": sl_data,
        "server": srv,
        "memory": stats_json.get("memory") or {},
        "cache": stats_json.get("cache") or {},
        "kv_pool": stats_json.get("kv_pool"),
        "engine_errors": int(eng.get("errors", 0) or 0),
        "total_errors": int((stats_json.get("totals") or {}).get("errors", 0) or 0),
    }

    report = {
        "url": args.url,
        "model": args.model,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "single_user": single_user_out,
        "single_user_summary": single_summary,
        "concurrent": concurrent_out,
        "post_check": post_check,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
