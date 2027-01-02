#!/usr/bin/env bash
# Server speed gate: `xtx serve` with the flags of real use, for each supported model (docs/TESTING.md). Single requests, requests at
# the same time, a request that arrives during an answer, and images for a model that reads them. The metrics and the limits
# are in tools/serve_gate.py; the flags, depths and baseline of a model are in tools/profiles/<model>.sh (SERVE_*).
# Usage: tools/serve_gate.sh [MODEL...] [--quick] [--starts N] [--image IMG] [--wait S] [--out DIR] [--write-baseline] [-- ENV=VAL ...]
#   MODEL             names of tools/profiles (default: each profile with SERVE_FLAGS)
#   --quick           short prompts, the first depth, the largest parallel count, one image (subset of the full run)
#   --starts N        server starts (default 2; --write-baseline: 5). The gate compares the medians.
#   --image IMG       measure a built image (its /app) in place of this tree (target/release/xtx and kernels/)
#   --write-baseline  write the baseline of the model from this run (explicit only; full runs only)
# Exit: 0 pass, 1 worse than the baseline, 2 run error, 3 GPU busy.
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
. tools/gpu_wait.sh
need_corpus
MODELS=; QUICK=; STARTS=; IMG=; WAIT=0; OUT=out/serve_gate/$(date +%Y%m%d-%H%M%S); WRITE=; EXTRA=(); PORT=18107; NAME=xtx-serve-gate
while [ $# -gt 0 ]; do case "$1" in
  --quick) QUICK=--quick; shift;; --starts) STARTS=$2; shift 2;; --image) IMG=$2; shift 2;; --wait) WAIT=$2; shift 2;; --out) OUT=$2; shift 2;;
  --write-baseline) WRITE=1; shift;; --) shift; for x in "$@"; do EXTRA+=(-e "$x"); done; break;; -*) sed -n 2,14p "$0"; exit 2;; *) MODELS="$MODELS $1"; shift;; esac; done
[ -n "$WRITE$QUICK" ] && [ "$WRITE$QUICK" = 1--quick ] && { echo "--write-baseline needs the full run" >&2; exit 2; }
MODELS=${MODELS:-$(grep -l '^SERVE_FLAGS=' tools/profiles/*.sh | sed 's|.*/||; s|\.sh$||')}
STARTS=${STARTS:-$([ -n "$WRITE" ] && echo 5 || echo 2)}
if [ -n "$IMG" ]; then LABEL="image $IMG"; else LABEL="$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src kernels || echo +dirty)"; fi
TEXT=$(IFS=,; echo "${_corpus[*]}")
mkdir -p "$OUT"; trap 'docker rm -f $NAME > /dev/null 2>&1' EXIT
RC=0
for m in $MODELS; do
  [ -f "tools/profiles/$m.sh" ] || { echo "no profile tools/profiles/$m.sh" >&2; exit 2; }
  unset "${!SERVE_@}"; . "tools/profiles/$m.sh"
  [ -n "${SERVE_FLAGS:-}" ] || { echo "$m: no SERVE_FLAGS in the profile" >&2; exit 2; }
  files=()
  for s in $(seq "$STARTS"); do
    gpu_wait "$SERVE_VRAM_MB" "$WAIT" || exit 3
    # the same start state: no page of this file in the page cache, so new text reads it from the disk
    [ -n "${SERVE_DROP:-}" ] && python3 -c 'import os,sys; f=os.open(sys.argv[1], os.O_RDONLY); os.posix_fadvise(f, 0, 0, os.POSIX_FADV_DONTNEED)' "$XTX_MODELS${SERVE_DROP#/models}"
    if [ -n "$IMG" ]; then W=(--entrypoint /app/xtx "$IMG"); else W=(-v "$PWD:/w:ro" -w /w --entrypoint /w/target/release/xtx "$XTX_IMAGE"); fi
    docker rm -f $NAME > /dev/null 2>&1
    # shellcheck disable=SC2086
    docker run -d --name $NAME --user "$(id -u):$(id -g)" $XTX_GPU --ulimit memlock=-1 --memory 15g --memory-swap 15g -e HOME=/tmp -e LD_LIBRARY_PATH=/opt/rocm/lib \
      -e XTX_ARG_DRAFT_VOCAB=32768 -e XTX_ARG_DRAFT_VOCAB_STATE= ${EXTRA[@]+"${EXTRA[@]}"} -p 127.0.0.1:$PORT:$PORT -v "$XTX_MODELS:/models:ro" "${W[@]}" \
      serve --host 0.0.0.0 --port $PORT $SERVE_FLAGS > /dev/null || exit 2
    ok=; for _ in $(seq 300); do curl -sf http://127.0.0.1:$PORT/health > /dev/null && { ok=1; break; }; docker ps -q -f name=$NAME | grep -q . || break; sleep 1; done
    [ -n "$ok" ] || { docker logs $NAME 2>&1 | tail -5; echo "$m: the server does not start" >&2; exit 2; }
    echo "== $m, $LABEL, start $s of $STARTS"
    f=$OUT/${m}_$s.json
    # shellcheck disable=SC2086
    python3 tools/serve_gate.py run http://127.0.0.1:$PORT "$f" --text "$TEXT" --depths "$SERVE_DEPTHS" --par "${SERVE_PAR:-}" --images "${SERVE_IMAGES:-}" $QUICK; r=$?
    docker logs $NAME > "$OUT/${m}_$s.log" 2>&1; docker rm -f $NAME > /dev/null 2>&1
    [ $r -eq 0 ] || { tail -5 "$OUT/${m}_$s.log"; exit 2; }
    files+=("$f")
  done
  if [ -n "$WRITE" ]; then python3 tools/serve_gate.py baseline "$SERVE_BASE" "$LABEL" "${files[@]}" || exit 2
  else python3 tools/serve_gate.py compare "$SERVE_BASE" "${files[@]}" | tee "$OUT/$m.txt"; r=${PIPESTATUS[0]}; [ "$r" -gt "$RC" ] && RC=$r; fi
done
exit $RC
