#!/usr/bin/env bash
# README benchmark window (docs/PERFORMANCE.md): xtx and the reference llama.cpp build on the same GPU, with the same token ids and the same
# protocol, for the two models of the README table. Re-runnable (each run writes a new directory).
#
# Protocol (both engines, through their HTTP servers): tools/llama_depth.py. Per depth D: one request fills the cache with
# D tokens; then 1 warm-up + REPS requests, each = the cached D-token prefix + a new 2048-token chunk (prefill speed at
# depth D from the server timings) + 128 greedy tokens (decode speed). Qwen4: the second GGUF shard (PLE table) leaves the page
# cache before each server start, so these chunks read it from the disk (new text); then the same chunks again = warm prefill. Medians of the REPS requests. Token ids: real text
# (the CORPUS files of tools/env.sh), tokenised once per model by `xtx tokenize --add-bos` (no GPU); BOTH engines get the
# SAME id list (JSON file). VRAM: peak of the device counter during the run minus the idle value before the server start.
#
# Engines and flags (ctx: Qwen4 131072, Muse 49152 for both engines; -np 1):
#   xtx serve      Qwen4: -ub 2048 -ctk f16 -ctv q8_0 --cache-ram 1024 (the defaults); plain: --spec-type none;
#                  MTP2: --spec-type draft-mtp --spec-draft-n-max 2 --mtp-adaptive off, XTX_Q4_NGRAM=0 (MTP drafts only,
#                  as llama.cpp draft-mtp: no prompt-lookup drafts). Muse: --cache-ram 1024 (default -ub, f16 KV);
#                  plain: --spec-type none; drafts: -md with the DFlash2 drafter.
#   llama-server   /app/llama-server of the image LLAMA_BENCH_IMAGE (or $LLAMA_BIN/llama-server when it is not set), -ngl 99 -fa on -t 4 -lm dio --cache-ram 1024
#                  --jinja, KV = the xtx default of the model (Qwen4 -ctk f16 -ctv q8_0, Muse -ctk f16 -ctv f16),
#                  -ub = the best of 512 / 1024 / 2048 from a short check at depth 4096 (prefill speed, 2 requests after
#                  1 warm-up; decode does not depend on -ub), -b = max(ub, 2048). Qwen4 MTP2: --spec-type draft-mtp
#                  --spec-draft-n-max 2 (the build supports draft-mtp for qwen4exp). Muse drafts:
#                  --spec-type draft-dflash2 with the same drafter, --spec-draft-n-max 15 (its best mean over 6 prompts).
# Order: per depth the engines alternate (xtx plain, llama.cpp plain, xtx MTP2, llama.cpp MTP2); one server at a time;
# Qwen4 first, then Muse (never together).
#
# Usage: tools/readme_bench.sh [qwen4] [muse]     (default: both)     env: REPS (3), ENGINES (xp lp xm lm; "xp xm" measures only xtx), LONG=1 (the long contexts: Qwen4 240k, Muse 128k to 480k; about 2 hours) or LONG=1m (Muse 960k of 1048576 tokens, without drafts, V cache q8_0; about 2.5 hours), LLAMA_BENCH_IMAGE, CORPUS (tools/env.sh)
# Pre-conditions: the live service is stopped by the wrapper (this script never stops or starts a service); free VRAM:
# Qwen4 about 21 GB, Muse about 15 GB (checked before each model; exit 3 when the GPU is busy).
# Output: out/readme_bench/<date>/ : ids_<model>.json, <model>_<engine>_<depth>.json (tools/llama_depth.py), ubcheck_*,
#   meta.json (flags, -ub choice, VRAM, revisions), steps.log, server logs; table.md = tools/readme_table.py DIR.
# Time: about 75 min (build 3; Qwen4 about 45: -ub check 3 servers, 3 depths x 4 servers; Muse about 35: -ub check
# 3 servers, 2 depths x 4 servers). A GPU fault or reset in the kernel log stops the window.
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
need_corpus
DEFAULT_MODELS="qwen4"  # @model qwen4
DEFAULT_MODELS="$DEFAULT_MODELS muse"  # @model muse
MODELS=${*:-$DEFAULT_MODELS}
ENGINES_ENV=${ENGINES:-}; REPS=${REPS:-3}; CH=2048; GEN=128
O=out/readme_bench/$(date +%Y%m%d-%H%M); mkdir -p "$O"; chmod 700 "$O"
PX=18101; PL=18102; NX=xtx-readme-serve; NL=llama-readme-serve
Q4M=$XTX_Q4_MODEL  # @model qwen4
MUSEM=${XTX_MUSE_MODEL:-/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf}  # @model muse
MUSED=${XTX_MUSE_DRAFT:-/models/meta-models/Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}  # @model muse
log() { echo "[$(date +%T)] $*" | tee -a "$O/steps.log"; }
CARD=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read -r d; do [ -f "$d/mem_info_vram_used" ] && echo "$d" && break; done)
used_mib() { echo $(( $(cat "$CARD/mem_info_vram_used") >> 20 )); }
total_mib() { echo $(( $(cat "$CARD/mem_info_vram_total") >> 20 )); }
( while :; do echo "$(date +%s) $(( $(cat "$CARD/mem_info_vram_used" 2>/dev/null || echo 0) >> 20 ))"; sleep 1; done ) > "$O/vram.samples" &
SAMPLER=$!
cleanup() { kill $SAMPLER 2>/dev/null; docker rm -f $NX $NL > /dev/null 2>&1; }
trap cleanup EXIT
# (the sample of the start second can still be the value of the previous server)
vram_peak() { awk -v from="$1" '$1 > from + 1 { if ($2 > m) m = $2 } END { print m + 0 }' "$O/vram.samples"; }
klog() { { dmesg 2>/dev/null || journalctl -k -n 2000 --no-pager 2>/dev/null; } | grep -iE 'amdgpu|kfd|gpu reset|page fault|ring .*timeout' | tail -n 50; }
klog > "$O/klog_start.txt" 2>/dev/null || true
klog_check() {  # new fault / reset lines since the start -> stop the window
  klog > "$O/klog_now.txt" 2>/dev/null || true
  local new; new=$(diff "$O/klog_start.txt" "$O/klog_now.txt" 2>/dev/null | grep '^>' | grep -iE 'page fault|gpu reset|timeout|VM_L2|hang' || true)
  [ -z "$new" ] && return 0
  log "KERNEL LOG: new GPU fault / reset lines after $1. STOP: do not rerun before analysis."; echo "$new" >> "$O/steps.log"; exit 1
}
wait_health() { for _ in $(seq 1 300); do curl -fsS "$1/health" > /dev/null 2>&1 && return 0; docker ps -q -f name="$2" | grep -q . || return 1; sleep 2; done; return 1; }

log "readme bench $O: HEAD $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo '+dirty'); models: $MODELS; REPS $REPS"
U0=$(used_mib)
[ "$U0" -gt 3072 ] && { log "GPU busy: $U0 MiB of VRAM in use (stop the other GPU users first; this script never does)"; exit 3; }
./build.sh > "$O/build.txt" 2>&1 || { log "build FAILED (see $O/build.txt)"; exit 1; }
# the reference llama.cpp: an image with /app/llama-server (LLAMA_BENCH_IMAGE), or $LLAMA_BIN in $LLAMA_IMAGE
if [ -n "${LLAMA_BENCH_IMAGE:-}" ]; then
  LRUN="--entrypoint /app/llama-server -e LD_LIBRARY_PATH=/app:/opt/rocm/lib $LLAMA_BENCH_IMAGE"
else
  LRUN="--entrypoint /lb/llama-server -e LD_LIBRARY_PATH=/lb:/opt/rocm/lib -v $LLAMA_BIN:/lb:ro $LLAMA_IMAGE"
fi
LVER=$(docker run --rm $LRUN --version 2>&1 | grep -iE 'version|built' | head -2 | tr '\n' ' ')
log "llama.cpp reference: ${LLAMA_BENCH_IMAGE:-LLAMA_BIN} $LVER"

# ids: real text of the CORPUS files, tokenised by xtx (no GPU device); JSON list for tools/llama_depth.py
mk_ids() {  # NAME MODEL NEED
  local f="$O/ids_$1"
  docker run --rm --user "$(id -u):$(id -g)" $CORPUS_VOLS -v "$PWD:/w" -v "$XTX_MODELS:/models:ro" -w /w "$XTX_IMAGE" \
    sh -c "cat ${FILLER//,/ } | head -c $(( $3 > 520000 ? 4500000 : 2000000 )) > /tmp/c.txt && ./target/release/xtx tokenize $2 --file /tmp/c.txt --add-bos" > "$f.txt" 2> "$f.err" || return 1
  python3 - "$f.txt" "$f.json" "$3" <<'PY'
import json, sys
v = [int(x) for x in open(sys.argv[1]).read().split()]
n = int(sys.argv[3])
if len(v) < n: sys.exit(f"{len(v)} ids < {n} needed")
json.dump(v[:n], open(sys.argv[2], "w")); print(f"{n} ids (of {len(v)})")
PY
  rm -f "$f.txt"
}

# servers: ENGINE in xp (xtx plain), xm (xtx MTP2), lp (llama.cpp plain), lm (llama.cpp MTP2)
up() {  # ENGINE -> server on its port; sets URL, T0, BASE
  local e=$1
  docker rm -f $NX $NL > /dev/null 2>&1
  for _ in $(seq 1 30); do [ "$(used_mib)" -le $(( U0 + 512 )) ] && break; sleep 1; done  # the previous server's VRAM is free
  # both engines start with the same state: no page of the file $DROP in the page cache (then new text reads it from the disk)
  [ -n "$DROP" ] && python3 -c 'import os,sys; f=os.open(sys.argv[1], os.O_RDONLY); os.posix_fadvise(f, 0, 0, os.POSIX_FADV_DONTNEED)' "$DROP"
  BASE=$(used_mib); T0=$(date +%s)
  case $e in
    x*) local X="" XE=""
        [ "$MODEL" = qwen4 ] && { if [ $e = xm ]; then X="--spec-type draft-mtp --spec-draft-n-max 2 --mtp-adaptive off"; XE="-e XTX_Q4_NGRAM=0"; else X="--spec-type none"; fi; }
        [ "$MODEL" = muse ] && { X="--spec-type none"; [ $e = xm ] && X="-md $MUSED" XE="-e XTX_DENSE_LOOKUP=off"; }  # @model muse
        log "start xtx serve ($e): $XFLAGS $X ${XE:+(env ${XE#-e })}"
        docker run -d --name $NX --user "$(id -u):$(id -g)" $XTX_GPU -e LD_LIBRARY_PATH=/opt/rocm/lib -e HOME=/tmp $XE -p 127.0.0.1:$PX:$PX -v "$PWD:/w:ro" -v "$XTX_MODELS:/models:ro" -w /w \
          "$XTX_IMAGE" ./target/release/xtx serve -m "$M" --host 0.0.0.0 --port $PX $XFLAGS $X > /dev/null
        URL=http://127.0.0.1:$PX; NAME=$NX;;
    l*) local X="--spec-type none"; [ $e = lm ] && X="--spec-type draft-mtp --spec-draft-n-max 2"
        [ $e$MODEL = lmmuse ] && X="--spec-type draft-dflash2 -md $MUSED -ngld 99 --spec-draft-n-max 15"  # @model muse
        local U=; [ $e$MODEL${LONG:+long} = lmqwen4long ] && U=1024  # @model qwen4 (-ub 2048 with MTP does not fit in 24 GB at -c 262144)
        log "start llama-server ($e): $LFLAGS -ub ${U:=$UB} -b $(( U > 2048 ? U : 2048 )) $X"
        docker run -d --name $NL --user "$(id -u):$(id -g)" $XTX_GPU -e HOME=/tmp -p 127.0.0.1:$PL:$PL \
          -v "$XTX_MODELS:/models:ro" $LRUN -m "$M" --host 0.0.0.0 --port $PL $LFLAGS \
          -ub $U -b $(( U > 2048 ? U : 2048 )) $X > /dev/null
        URL=http://127.0.0.1:$PL; NAME=$NL;;
  esac
  if wait_health $URL $NAME; then log "  ready after $(( $(date +%s) - T0 )) s (VRAM idle $BASE MiB)"; return 0; fi
  log "  server $e NOT healthy"; docker logs $NAME > "$O/${MODEL}_${e}_fail.log" 2>&1; docker rm -f $NAME > /dev/null 2>&1; return 1
}
down() {  # ENGINE TAG: logs, stop, VRAM peak -> meta lines
  local n=$NX; [[ $1 == l* ]] && n=$NL
  docker logs $n > "$O/${MODEL}_$2.log" 2>&1; docker stop -t 10 $n > /dev/null 2>&1; docker rm -f $n > /dev/null 2>&1
  local pk; pk=$(vram_peak "$T0"); echo "$MODEL $2 $BASE $pk" >> "$O/vram.txt"
  log "  stopped; VRAM peak $pk MiB (idle before $BASE MiB: $(( pk - BASE )) MiB for the server)"
  klog_check "$MODEL $2"
}
depth() {  # ENGINE DEPTH REPS TAG
  timeout --kill-after=20 14400 python3 tools/llama_depth.py --url $URL --ids "$O/ids_$MODEL.json" --depths $2 --chunk $CH --gen $GEN \
    --reps $3 --warmup 1 $WARM --label "$MODEL-$1" --json "$O/${MODEL}_$4.json" >> "$O/steps.log" 2>&1 || log "  llama_depth $4 FAILED (rc $?)"
  grep "RESULT $MODEL-$1 depth $2:" "$O/steps.log" | tail -1 | sed 's/^/  /'
  if [ -n "$WARM" ]; then grep "WARM $MODEL-$1 depth $2:" "$O/steps.log" | tail -1 | sed 's/^/  /'; fi
}

for MODEL in $MODELS; do
  WARM= DROP= UBS=
  case $MODEL in
    # @model qwen4 begin
    qwen4) M=$Q4M; NEED_MB=21504; DEPTHS="4096 32768 98304"; ENGINES="xp lp xm lm"; XUB=2048
           WARM=--warm-pass; DROP=$XTX_MODELS${Q4M#/models}; DROP=${DROP/00001-of/00002-of}   # the PLE table (second shard)
           XFLAGS="-c 131072 -np 1 -ub 2048 -b 2048 -ctk f16 -ctv q8_0 --cache-ram 1024 --budget-mb 23500"
           LFLAGS="-c 131072 -np 1 -ngl 99 -fa on -t 4 -lm dio --cache-ram 1024 --jinja -ctk f16 -ctv q8_0"
           [ -n "${LONG:-}" ] && { DEPTHS=245760; XFLAGS=${XFLAGS/131072/262144}; LFLAGS=${LFLAGS/131072/262144}; };;
    # @model qwen4 end
    # @model muse begin
    muse)  M=$MUSEM; NEED_MB=19000; DEPTHS="4096 32768"; ENGINES="xp lp xm lm"; XUB=2048
           XFLAGS="-c 49152 -np 1 --cache-ram 1024"
           LFLAGS="-c 49152 -np 1 -ngl 99 -fa on -t 4 -lm dio --cache-ram 1024 --jinja -ctk f16 -ctv f16"
           [ -n "${LONG:-}" ] && { DEPTHS="131072 262144 491520"; XFLAGS=${XFLAGS/49152/524288}; LFLAGS=${LFLAGS/49152/524288}; }
           # 1048576 tokens fit only with a q8_0 V cache and no drafter; llama.cpp only with -ub 512
           [ "${LONG:-}" = 1m ] && { DEPTHS=983040; ENGINES="xp lp"; UBS=512; XFLAGS="-c 1048576 -np 1 --cache-ram 1024 -ctv q8_0 -ub 1024 --snapshots 2 --budget-mb 24300"
             LFLAGS="-c 1048576 -np 1 -ngl 99 -fa on -t 4 -lm dio --cache-ram 1024 --jinja -ctk f16 -ctv q8_0"; }
           [ "${LONG:-}" = 768k ] && { DEPTHS=737280; UBS=512; XFLAGS="-c 786432 -np 1 --cache-ram 1024 -ctv q8_0 -ub 1024 --snapshots 2 --budget-mb 24300"
             LFLAGS="-c 786432 -np 1 -ngl 99 -fa on -t 4 -lm dio --cache-ram 1024 --jinja -ctk f16 -ctv q8_0"; }
           [ "${LONG:-}" = 1mq ] && { DEPTHS=983040; UBS=512; XFLAGS="-c 1048576 -np 1 --cache-ram 1024 -ctk q8_0 -ctv q8_0 -ub 1024 --snapshots 2 --budget-mb 24300"
             LFLAGS="-c 1048576 -np 1 -ngl 99 -fa on -t 4 -lm dio --cache-ram 1024 --jinja -ctk q8_0 -ctv q8_0"; };;
    # @model muse end
    *) log "unknown model $MODEL"; exit 2;;
  esac
  free=$(( $(total_mib) - $(used_mib) ))
  [ $free -lt $NEED_MB ] && { log "GPU busy for $MODEL: $free MiB free, need $NEED_MB"; exit 3; }
  ENGINES=${ENGINES_ENV:-$ENGINES}
  dmax=${DEPTHS##* }
  mk_ids $MODEL "$M" $(( dmax + (REPS + 3) * CH )) > "$O/ids_$MODEL.log" 2>&1 || { log "ids for $MODEL FAILED: $(tail -2 "$O/ids_$MODEL.log" "$O/ids_$MODEL.err")"; exit 1; }
  log "== $MODEL: ids $(cat "$O/ids_$MODEL.log"); depths $DEPTHS; engines $ENGINES"
  # llama.cpp -ub check (prefill at depth 4096, 2 requests after 1 warm-up)
  best=0; UBBEST=0; UBS=${UBS:-512 1024 2048}; [[ "$ENGINES" == *l* ]] || UBS=   # (only xtx: no check)
  for UB in $UBS; do
    up lp || { log "STOP: llama-server does not start for $MODEL (see ${MODEL}_lp_fail.log)"; exit 1; }
    timeout 1200 python3 tools/llama_depth.py --url $URL --ids "$O/ids_$MODEL.json" --depths 4096 --chunk $CH --gen 16 --reps 2 --warmup 1 \
      --label "$MODEL-ubcheck-$UB" --json "$O/ubcheck_${MODEL}_$UB.json" >> "$O/steps.log" 2>&1
    pp=$(python3 -c 'import json,sys,statistics as s; d=json.load(open(sys.argv[1]))["depths"]["4096"]; print(int(s.median(d["pp"])))' "$O/ubcheck_${MODEL}_$UB.json" 2>/dev/null || echo 0)
    log "  -ub check $UB: prefill $pp tok/s at depth 4096"
    down lp ubcheck_$UB
    [ "$pp" -gt "$best" ] && { best=$pp; UBBEST=$UB; }
  done
  UB=$UBBEST; echo "$MODEL $UB $best" >> "$O/ub.txt"; log "  llama.cpp -ub for $MODEL: $UB (best prefill $best tok/s at 4096)"
  echo "$MODEL xtx $XFLAGS" >> "$O/flags.txt"; echo "$MODEL llama $LFLAGS -ub $UB" >> "$O/flags.txt"
  for D in $DEPTHS; do
    for e in $ENGINES; do
      up $e || { log "SKIP: server $e does not start for $MODEL at depth $D (see ${MODEL}_${e}_fail.log)"; continue; }
      depth $e $D $REPS ${e}_$D; down $e ${e}_$D
    done
  done
done
python3 - "$O" "$(git rev-parse --short HEAD)" "$LVER" <<'PY'
import json, sys
o = sys.argv[1]
meta = {"xtx_rev": sys.argv[2], "llama_version": sys.argv[3].strip(), "ub": {}, "flags": {}, "vram": {}}
for l in open(f"{o}/ub.txt"):
    m, ub, pp = l.split(); meta["ub"][m] = {"ub": int(ub), "pp_4096": int(pp)}
for l in open(f"{o}/flags.txt"):
    m, e, f = l.rstrip("\n").split(" ", 2); meta["flags"].setdefault(m, {})[e] = f
for l in open(f"{o}/vram.txt"):
    m, tag, base, pk = l.split(); meta["vram"].setdefault(m, {})[tag] = {"idle": int(base), "peak": int(pk), "server": int(pk) - int(base)}
json.dump(meta, open(f"{o}/meta.json", "w"), indent=1)
PY
python3 tools/readme_table.py "$O" > "$O/table.md" 2>&1 && cat "$O/table.md" | tee -a "$O/steps.log"
log "done: $O (table: $O/table.md; README: python3 tools/readme_table.py $O --update README.md)"
