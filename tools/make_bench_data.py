#!/usr/bin/env python3
"""Build a deterministic, zero-duplicate benchmark dataset from repository sources.

Produces in out/bench_data/:
  - unique_src.txt      : deduplicated raw text (>= 600 KB of mixed docs + Rust + HIP + Python)
  - unique_110k.ids     : tokenized integer IDs (>= 110,000 tokens), verified for 0 duplicate 32-grams
  - prompt_prose.txt    : fresh technical prose prompt (for 256-tok TG)
  - prompt_code.txt     : fresh Rust coding prompt (for 256-tok TG)
  - prompt_reason.txt   : fresh multi-step math/logic reasoning prompt (for 256-tok TG)
  - prompt_json.txt     : fresh structured JSON / tool-schema prompt (for 256-tok TG)
  - suffix_q.txt        : fresh question appended after 32k/98k context so long-ctx TG never repeats
"""
import glob
import os
import subprocess
import sys

OUT_DIR = "out/bench_data"
TARGET_TOKENS = 110_000
GRAM = 32

PROMPTS = {
    "prompt_prose.txt": (
        "<|im_start|>user\n"
        "Explain in clear technical detail how modern GPU memory hierarchies work on AMD RDNA3 "
        "(registers, LDS, L0/L1/L2, Infinity Cache, and HBM3), why memory-bound GEMV kernels differ "
        "from compute-bound WMMA GEMM kernels, and what practical bottlenecks limit batch-1 LLM decoding.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    ),
    "prompt_code.txt": (
        "<|im_start|>user\n"
        "Write a clean, idiomatic Rust implementation of a fixed-capacity generic LRU cache with O(1) "
        "`get` and `put` using an arena `Vec` of nodes (no `unsafe`, no external crates), followed by "
        "unit tests covering eviction, updates, and capacity-1 edge cases.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    ),
    "prompt_reason.txt": (
        "<|im_start|>user\n"
        "A distributed inference cluster has 3 GPU nodes with different throughputs: Node A processes "
        "180 tokens/s, Node B processes 120 tokens/s, and Node C processes 90 tokens/s. A batch of "
        "60 independent requests arrives simultaneously, where 20 requests need 500 tokens each, "
        "25 requests need 300 tokens each, and 15 requests need 800 tokens each. Requests cannot be "
        "split across nodes. Compute the theoretical lower bound on makespan, propose a greedy LPT "
        "schedule, and calculate the exact makespan and load imbalance of that schedule step by step.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    ),
    "prompt_json.txt": (
        "<|im_start|>user\n"
        "Produce a detailed JSON configuration document (valid JSON only, no markdown fences) describing "
        "an automated GPU CI benchmark pipeline with 4 stages (build, unit_tests, microbench, end_to_end), "
        "each containing environment variables, timeout limits, retry policies, hardware constraints, "
        "and regression thresholds for prefill tok/s, decode tok/s, and KL divergence.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    ),
    "suffix_q.txt": (
        "\n\n<|im_end|>\n<|im_start|>user\n"
        "Based strictly on the code and technical notes above, write a concise architectural review "
        "highlighting the three most critical performance mechanisms and proposing two concrete "
        "engineering improvements that have not been implemented yet.\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    ),
}


def gather_unique_sources() -> str:
    patterns = [
        "README.md",
        "kernels/models/qwen4/paged.hip",
        "src/*.rs",
        "kernels/models/qwen4/q4.hip",
        "kernels/models/qwen4/prefill.hip",
        "kernels/model.hip",
        "kernels/models/qwen4/big4.hip",
        "kernels/core/gemv.hip",
        "tools/*.py",
    ]
    files = []
    seen = set()
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            if os.path.isfile(f) and f not in seen:
                seen.add(f)
                files.append(f)

    # Deduplicate 4-line windows so boilerplate headers/macros never create 32-gram repeats
    seen_windows = set()
    parts = []
    for f in files:
        with open(f, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
        kept = [f"\n### FILE: {f} ###\n"]
        buf = []
        for ln in lines:
            s = ln.strip()
            buf.append(s)
            if len(buf) > 4:
                buf.pop(0)
            if len(buf) == 4 and sum(len(x) for x in buf) >= 40:
                key = "\n".join(buf)
                if key in seen_windows:
                    continue
                seen_windows.add(key)
            kept.append(ln)
        parts.append("".join(kept))
    return "".join(parts)


def tokenize_file(model_path: str, txt_path: str) -> list[int]:
    out = subprocess.check_output(
        ["./target/release/xtx", "tokenize", model_path, "--file", txt_path],
        text=True,
    )
    ids = []
    for tok in out.replace(",", " ").split():
        try:
            ids.append(int(tok))
        except ValueError:
            pass
    return ids


def verify_and_dedup_tokens(ids: list[int], target: int) -> tuple[list[int], int]:
    """Filter out any window that would create a duplicate 32-gram."""
    seen = set()
    clean = []
    skipped = 0
    i = 0
    n = len(ids)
    while i < n and len(clean) < target:
        if len(clean) >= GRAM - 1:
            g = tuple(clean[-(GRAM - 1):] + [ids[i]])
            if g in seen:
                # Skip ahead 64 tokens to break out of any repeated block
                i += 64
                skipped += 64
                continue
            seen.add(g)
        clean.append(ids[i])
        i += 1
    return clean, skipped


def main():
    if len(sys.argv) < 2:
        print("usage: make_bench_data.py <model.gguf>", file=sys.stderr)
        sys.exit(2)
    model = sys.argv[1]
    os.makedirs(OUT_DIR, exist_ok=True)

    for fname, content in PROMPTS.items():
        p = os.path.join(OUT_DIR, fname)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(content)
        tids = tokenize_file(model, p)
        with open(p.replace(".txt", ".ids"), "w", encoding="utf-8") as fh:
            fh.write(" ".join(str(x) for x in tids) + "\n")
        print(f"wrote {fname}: {len(tids)} tokens")

    raw_text = gather_unique_sources()
    src_path = os.path.join(OUT_DIR, "unique_src.txt")
    # 900 KB is ~240k tokens -> plenty of headroom for 110k strictly unique tokens
    with open(src_path, "w", encoding="utf-8") as fh:
        fh.write(raw_text[:950_000])
    print(f"wrote {src_path}: {min(len(raw_text), 950_000)} bytes")

    raw_ids = tokenize_file(model, src_path)
    print(f"tokenized raw corpus: {len(raw_ids)} tokens")

    clean_ids, skipped = verify_and_dedup_tokens(raw_ids, TARGET_TOKENS)
    if len(clean_ids) < TARGET_TOKENS:
        raise RuntimeError(f"only {len(clean_ids)} unique tokens < {TARGET_TOKENS}")

    # Final independent audit of 32-gram uniqueness
    grams = set()
    dups = 0
    for j in range(len(clean_ids) - GRAM + 1):
        g = tuple(clean_ids[j : j + GRAM])
        if g in grams:
            dups += 1
        else:
            grams.add(g)
    assert dups == 0, f"expected 0 duplicate {GRAM}-grams, found {dups}"

    ids_path = os.path.join(OUT_DIR, "unique_110k.ids")
    with open(ids_path, "w", encoding="utf-8") as fh:
        fh.write(" ".join(str(x) for x in clean_ids) + "\n")
    print(f"wrote {ids_path}: {len(clean_ids)} tokens (skipped {skipped}, duplicate {GRAM}-grams: {dups})")

    # Build 32k and 98k long-context TG prompt files: unique prefix + fresh question suffix
    suf_ids = [int(x) for x in open(os.path.join(OUT_DIR, "suffix_q.ids")).read().split()]
    for depth in (32768, 98304):
        pref_len = depth - len(suf_ids)
        combined = clean_ids[:pref_len] + suf_ids
        outp = os.path.join(OUT_DIR, f"ctx_{depth}_q.ids")
        with open(outp, "w", encoding="utf-8") as fh:
            fh.write(" ".join(str(x) for x in combined) + "\n")
        print(f"wrote {outp}: {len(combined)} tokens (prefix {pref_len} + fresh question {len(suf_ids)})")


if __name__ == "__main__":
    main()
