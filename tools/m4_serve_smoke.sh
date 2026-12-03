#!/bin/sh
# run inside the dev container: ./run.sh sh tools/m4_serve_smoke.sh   -- functional test of xtx serve inside the dev container (partial model: text is garbage, tests protocol/caching)
M=${XTX_MODEL:-/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf}
./target/release/xtx serve $M --layers 3 --vocab-limit 16384 --ctx 2048 --ub 64 --mtp 3 --port 18555 --host 127.0.0.1 --budget-mb 1240 --cache-ram 200 > out/m4/serve_partial.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -fs 127.0.0.1:18555/health > /dev/null && break; sleep 1; done
python3 tools/serve_smoke.py http://127.0.0.1:18555 --host-cache
kill $SP
