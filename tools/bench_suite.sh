#!/usr/bin/env bash
# Clean, reproducible, zero-duplicate benchmark suite for Qwen4-35B-A3B on RX 7900 XTX.
# Usage:
#   ./tools/bench_suite.sh <tag> [ENV=VAL ...]
# Example:
#   ./tools/bench_suite.sh baseline_main
#   ./tools/bench_suite.sh test_pfsel XTX_Q4_PFSEL=4096
#
# Pre-condition: stop production container (qwen4) before running so the GPU is idle.
set -euo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh

TAG="${1:?usage: bench_suite.sh <tag> [ENV=VAL ...]}"
shift
ENV_ARGS=("$@")
M="${XTX_Q4_MODEL:-/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}"
OUT="out/bench/$TAG"
mkdir -p "$OUT"

# Ensure zero-duplicate dataset exists
if [ ! -f out/bench_data/unique_110k.ids ]; then
  echo "Generating zero-duplicate benchmark dataset..."
  docker run --rm --user $(id -u):$(id -g) -v "$PWD":/w -v "$XTX_MODELS":/models:ro -w /w "$XTX_IMAGE" \
    python3 tools/make_bench_data.py "$M"
fi

echo "=== Bench Suite: $TAG (git $(git rev-parse --short HEAD), env: ${ENV_ARGS[*]:-<default>}) ==="

# 1. Prefill on strictly unique 110k token stream (0 duplicate 32-grams)
run_pp() {
  local depth="$1" ctx="$2" reps="$3"
  echo "--- [PP] depth=$depth ctx=$ctx reps=$reps ---"
  ./run.sh env ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} ./target/release/xtx decode-bench "$M" \
    --tokens-file /w/out/bench_data/unique_110k.ids --prompt-len "$depth" \
    --ctx "$ctx" --ub 2048 --ple on --pp-reps "$reps" --n 1 --runs 1 --budget-mb 23500 \
    > "$OUT/pp_${depth}.log" 2>&1
  grep -E "^(q4-opt:|prefill:|prefill reps:)" "$OUT/pp_${depth}.log"
}
run_pp 4096  8192   3
run_pp 32768 40960  3
run_pp 98304 131072 2

# 2. Short-context TG on 4 fresh diverse prompts (256 tokens x 3 runs each, plain + MTP2)
for p in prose code reason json; do
  echo "--- [TG short] prompt=$p (n=256, runs=3, MTP2) ---"
  ./run.sh env ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} ./target/release/xtx decode-bench "$M" \
    --tokens-file "/w/out/bench_data/prompt_${p}.ids" \
    --ctx 4096 --ub 2048 --ple on --n 256 --runs 3 --mtp 2 --budget-mb 23500 \
    > "$OUT/tg_short_${p}.log" 2>&1
  grep -E "^(decode 256|MTP2)" "$OUT/tg_short_${p}.log" || tail -n 8 "$OUT/tg_short_${p}.log"
done

# 3. Long-context TG on unique prefix + fresh unseen question (128 tokens x 2 runs, plain + MTP2)
run_tg_long() {
  local depth="$1" ctx="$2"
  echo "--- [TG long] depth=$depth (n=128, runs=2, MTP2) ---"
  ./run.sh env ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} ./target/release/xtx decode-bench "$M" \
    --tokens-file "/w/out/bench_data/ctx_${depth}_q.ids" \
    --ctx "$ctx" --ub 2048 --ple on --n 128 --runs 2 --mtp 2 --budget-mb 23500 \
    > "$OUT/tg_long_${depth}.log" 2>&1
  grep -E "^(decode 128|MTP2)" "$OUT/tg_long_${depth}.log" || tail -n 8 "$OUT/tg_long_${depth}.log"
}
run_tg_long 32768 40960
run_tg_long 98304 131072

# 4. Multi-turn realistic 6-turn coding session via live xtx serve (default hybrid KV + MTPa3 + adaptive draft vocab + SuffixDecoding + prompt cache)
echo "--- [Multi-turn] 6 sequential coding turns (xtx serve) ---"
SRV_NAME="xtx-bench-srv-$$"
cleanup_srv() { docker rm -f "$SRV_NAME" >/dev/null 2>&1 || true; }
trap cleanup_srv EXIT
docker run -d --rm --name "$SRV_NAME" --user $(id -u):$(id -g) $XTX_GPU \
  -p 127.0.0.1:8099:8099 \
  -e LD_LIBRARY_PATH=/opt/rocm/lib \
  -v "$PWD":/w -v "$XTX_MODELS":/models:ro -w /w "$XTX_IMAGE" \
  env ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} ./target/release/xtx serve \
    -m "$M" --alias qwen4-35b-a3b --host 0.0.0.0 --port 8099 \
    -c 32768 -ub 2048 -b 2048 -np 1 --jinja \
    --spec-type draft-mtp --cache-ram 1024 --budget-mb 23500 \
  > "$OUT/serve.cid" 2>&1
for _ in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:8099/health >/dev/null 2>&1; then break; fi
  sleep 2
done
python3 tools/bench_multiturn.py http://127.0.0.1:8099 "$OUT/multiturn.json" 256 | tee "$OUT/multiturn.log"
docker logs "$SRV_NAME" > "$OUT/serve.log" 2>&1 || true
cleanup_srv
trap - EXIT

# 5. Parse all logs into structured summary.json & summary.md
python3 - "$TAG" "$OUT" "${ENV_ARGS[*]:-}" <<'PY'
import json, os, re, subprocess, sys

tag, out_dir, env_str = sys.argv[1], sys.argv[2], sys.argv[3]
sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()

def read_log(name):
    p = os.path.join(out_dir, name)
    return open(p).read() if os.path.exists(p) else ""

prefill = {}
for d in ("4096", "32768", "98304"):
    txt = read_log(f"pp_{d}.log")
    cold = re.search(r"^prefill:\s+\d+ tokens in [\d.]+ s \(([\d.]+) tok/s", txt, re.M)
    warm = re.search(r"^prefill reps:.*median ([\d.]+) tok/s \(min ([\d.]+), max ([\d.]+)\)", txt, re.M)
    prefill[d] = {
        "cold_tps": float(cold.group(1)) if cold else 0.0,
        "warm_median_tps": float(warm.group(1)) if warm else 0.0,
        "warm_min_tps": float(warm.group(2)) if warm else 0.0,
        "warm_max_tps": float(warm.group(3)) if warm else 0.0,
    }

def parse_tg(txt):
    pl = re.search(r"^decode \d+ tokens.*-> ([\d.]+) tok/s", txt, re.M)
    mtp = re.search(r"^MTP2 decode \d+ tokens.*median of \d+ runs ([\d.]+) ms/token wall -> ([\d.]+) tok/s;\s+acceptance \d+/\d+ = ([\d.]+) %,\s+([\d.]+) tokens per round", txt, re.M)
    gen_pfx = re.search(r"^generated:\s+(\[[^\]]*\])", txt, re.M)
    ident = "identity vs plain greedy" in txt and "IDENTICAL" in txt
    ms_tok = float(mtp.group(1)) if mtp else 0.0
    tpr = float(mtp.group(4)) if mtp else 0.0
    return {
        "plain_tps": float(pl.group(1)) if pl else 0.0,
        "mtp2_tps": float(mtp.group(2)) if mtp else 0.0,
        "mtp2_acc_pct": float(mtp.group(3)) if mtp else 0.0,
        "mtp2_tpr": tpr,
        "mtp2_ms_per_round": round(ms_tok * tpr, 3) if mtp else 0.0,
        "identical": ident,
        "generated_prefix": gen_pfx.group(1) if gen_pfx else "",
    }

tg_short = {p: parse_tg(read_log(f"tg_short_{p}.log")) for p in ("prose", "code", "reason", "json")}
tg_long = {d: parse_tg(read_log(f"tg_long_{d}.log")) for d in ("32768", "98304")}
mt_path = os.path.join(out_dir, "multiturn.json")
multiturn = json.load(open(mt_path)) if os.path.exists(mt_path) else {}

summary = {
    "tag": tag,
    "git_sha": sha,
    "env": env_str,
    "prefill": prefill,
    "tg_short": tg_short,
    "tg_long": tg_long,
    "multiturn": multiturn,
    "vram_peak_mb": (multiturn.get("stats_memory") or {}).get("xtx_vram_peak_mb", 0),
}
with open(os.path.join(out_dir, "summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2)

# Markdown report
lines = [
    f"# Benchmark Summary: `{tag}` (`{sha}`)",
    f"Env: `{env_str or 'default'}`",
    "",
    "## 1. Prefill (zero-duplicate 110k stream, `ub=2048`, `--ple on`)",
    "| Depth | Cold PP (tok/s) | Warm PP median (tok/s) | Min..Max |",
    "| --- | ---: | ---: | ---: |",
]
for d in ("4096", "32768", "98304"):
    r = prefill[d]
    lines.append(f"| {int(d)//1024}k ({d}) | {r['cold_tps']:.1f} | **{r['warm_median_tps']:.1f}** | {r['warm_min_tps']:.1f}..{r['warm_max_tps']:.1f} |")

lines += [
    "",
    "## 2. Short-Context Decode (4 fresh prompts, 256 tok x 3 runs)",
    "| Prompt | Plain TG (tok/s) | MTP2 TG (tok/s) | MTP2 ms/round | MTP2 Acc (%) |",
    "| --- | ---: | ---: | ---: | ---: |",
]
sp, sm, sr, sa = [], [], [], []
for p in ("prose", "code", "reason", "json"):
    r = tg_short[p]
    sp.append(r["plain_tps"]); sm.append(r["mtp2_tps"]); sr.append(r["mtp2_ms_per_round"]); sa.append(r["mtp2_acc_pct"])
    lines.append(f"| {p} | {r['plain_tps']:.1f} | **{r['mtp2_tps']:.1f}** | {r['mtp2_ms_per_round']:.2f} | {r['mtp2_acc_pct']:.1f}% |")
lines.append(f"| **Mean (4 prompts)** | **{sum(sp)/4:.1f}** | **{sum(sm)/4:.1f}** | **{sum(sr)/4:.2f}** | **{sum(sa)/4:.1f}%** |")

lines += [
    "",
    "## 3. Long-Context Decode (unique prefix + fresh unseen question, 128 tok x 2 runs)",
    "| Depth | Plain TG (tok/s) | MTP2 TG (tok/s) | MTP2 ms/round | MTP2 Acc (%) |",
    "| --- | ---: | ---: | ---: | ---: |",
]
for d in ("32768", "98304"):
    r = tg_long[d]
    lines.append(f"| {int(d)//1024}k ({d}) | {r['plain_tps']:.1f} | **{r['mtp2_tps']:.1f}** | {r['mtp2_ms_per_round']:.2f} | {r['mtp2_acc_pct']:.1f}% |")

if multiturn:
    turns = multiturn.get("turns", [])
    sum_ttft = sum(t.get("ttft_ms", 0.0) for t in turns)
    mean_ttft = sum_ttft / len(turns) if turns else 0.0
    lines += [
        "",
        "## 4. Multi-Turn Live Coding Session (6 sequential turns, `xtx serve` default hybrid KV + MTPa3 + SuffixDecoding)",
        f"- **Aggregate TG**: **{multiturn.get('agg_tg_tps', 0):.1f} tok/s** ({multiturn.get('total_gen_n', 0)} tok in {multiturn.get('total_gen_ms', 0):.0f} ms)",
        f"- **TTFT (6 turns)**: total **{sum_ttft:.1f} ms** (mean {mean_ttft:.1f} ms/turn)",
        f"- **Prompt cache reuse**: {multiturn.get('total_cache_n', 0)}/{multiturn.get('total_prompt_n', 0) + multiturn.get('total_cache_n', 0)} tokens",
        f"- **Draft acceptance**: {multiturn.get('total_draft_acc', 0)}/{multiturn.get('total_draft_n', 0)} ({multiturn.get('agg_draft_acc_pct', 0):.1f}%)",
    ]

md = "\n".join(lines) + "\n"
with open(os.path.join(out_dir, "summary.md"), "w") as fh:
    fh.write(md)
print("\n" + md)
PY
