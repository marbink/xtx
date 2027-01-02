# Tool profile of Qwen4-35B-A3B UD-IQ3_XXS. Only tools/serve_gate.sh reads it: this model is built in the other gate tools.
# server speed gate: the flags of the live service; three conversations use one KV pool
SERVE_FLAGS="-m $XTX_Q4_MODEL --mmproj ${XTX_MMPROJ:-/models/unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf} -c 262144 -np 3 --kv-pool-tokens 409600
 --prefill-chunk 512 -ub 2048 -b 2048 --snapshots 10 --cache-ram 5120 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --mtp-adaptive on -ctk q8_0 -ctv q8_0 --budget-mb 23800"
SERVE_DROP=${XTX_Q4_MODEL/00001-of/00002-of}   # the PLE table
SERVE_VRAM_MB=23800
SERVE_DEPTHS=4096,32768,100000
SERVE_PAR=2,3
SERVE_IMAGES=icon,earth,page                   # few, medium and many tokens
SERVE_BASE=tools/ref/serve_baseline.json
