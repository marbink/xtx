#!/usr/bin/env python3
"""KL check of teacher-forced logits (xtx q4-forward --dump DIR --last N writes DIR/logits.f32, N rows of the vocabulary).

  kl_compare.py compare REF_DIR CUR_DIR IDS_FILE       KL(ref || cur) per position, top-1 agreement, next-token NLL
  kl_compare.py summary DIR IDS_FILE                   compact summary (top-1 ids, NLL) as JSON on stdout
  kl_compare.py check-summary SUMMARY.json DIR IDS_FILE   top-1 agreement and NLL against a stored compact summary
Option --vocab N (any position): the row length of logits.f32 (default 248320, the Qwen4 vocabulary; the dense validation
model Llama 3.2 1B has 128256). A file whose size is not a multiple of N rows is an error.
Prints one JSON line per call (and a human line on stderr). Needs numpy (run inside the dev container)."""
import json
import sys

import numpy as np

V = 248320


def load(d):
    a = np.fromfile(f"{d}/logits.f32", dtype=np.float32)
    if len(a) % V:
        sys.exit(f"{d}/logits.f32: {len(a)} values, not a multiple of the vocabulary {V} (use --vocab N)")
    return a.reshape(-1, V)


def logp(x):
    x = x.astype(np.float64)
    x -= x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def ids_of(p):
    return np.array(open(p).read().split(), dtype=np.int64)


def nll(lp, ids):
    n = len(lp)
    pos = np.arange(len(ids) - n, len(ids))
    nxt = ids[pos[:-1] + 1]
    return float(-lp[np.arange(n - 1), nxt].mean())


def main():
    global V
    a = sys.argv[1:]
    if "--vocab" in a:
        i = a.index("--vocab")
        V = int(a[i + 1])
        del a[i:i + 2]
    if a[:1] == ["compare"]:
        r, c, ids = logp(load(a[1])), logp(load(a[2])), ids_of(a[3])
        n = min(len(r), len(c))
        r, c = r[-n:], c[-n:]
        kl = (np.exp(r) * (r - c)).sum(1)
        out = {"positions": n, "kl_mean": float(kl.mean()), "kl_max": float(kl.max()), "top1_pct": float(100 * (r.argmax(1) == c.argmax(1)).mean()),
               "nll_ref": nll(r, ids), "nll_cur": nll(c, ids)}
        print(json.dumps(out))
        print(f"KL mean {out['kl_mean']:.5f} max {out['kl_max']:.4f} | top1 {out['top1_pct']:.1f} % | NLL {out['nll_ref']:.4f} -> {out['nll_cur']:.4f}", file=sys.stderr)
    elif a[:1] == ["summary"]:
        lp, ids = logp(load(a[1])), ids_of(a[2])
        print(json.dumps({"positions": len(lp), "top1": lp.argmax(1).tolist(), "nll": nll(lp, ids)}))
    elif a[:1] == ["check-summary"]:
        s = json.load(open(a[1]))
        lp, ids = logp(load(a[2])), ids_of(a[3])
        t = np.array(s["top1"])
        n = min(len(t), len(lp))
        out = {"positions": n, "top1_pct": float(100 * (lp[-n:].argmax(1) == t[-n:]).mean()), "nll_ref": s["nll"], "nll_cur": nll(lp, ids)}
        print(json.dumps(out))
        print(f"vs stored summary: top1 {out['top1_pct']:.1f} % | NLL {out['nll_ref']:.4f} -> {out['nll_cur']:.4f}", file=sys.stderr)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
