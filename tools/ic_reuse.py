#!/usr/bin/env python3
"""Infinity Cache reuse map of one profiled segment (DESIGN.md "Infinity Cache study").

Usage: tools/ic_reuse.py PROFILE.json [--seg "round nd 3 h32k"] [--nt w,router,ab,state] [--cap 90] [--top 40]

Walks the segment's launch sites in launch order (one call of the segment = one round / step), maps every site to the
buffer it reads (weights: (layer, role); routed experts: (layer, role) with the distinct-expert bytes; GDN state:
(layer, state), read + written by gdn_bw / gdn_replay; KV: (layer, kv); LM head: full or compact draft head) and
computes, per buffer: touches per call, bytes, and the reuse distance = bytes that ALLOCATE in the Infinity Cache
between two consecutive touches (cyclic: the last touch of a call to the first of the next). With --nt, the sites of
those groups are non-allocating (XTX_IC semantics: w = main-model GEMV weights incl. the verify/decode LM head,
router, ab, state), so they do not count in the distances (but still count as touches of their own buffers).
A buffer is IC-eligible if its distance < --cap MB (the measured LRU capacity is ~96 MB; the default 90 leaves room
for activations). The "saving" columns are estimates, not measurements:
  bytes model  = bytes x (1 / 918 GB/s - 1 / 2600 GB/s)   (DRAM vs IC streaming, ic-bench bw)
  hot estimate = 0.6 x (measured p50 - max(floor, bytes / 2600 GB/s)), floor = 5.4 us (latency floor incl. one
                 boundary), only touches >= 0.25 MB; 0.6 = the median cold -> hot gain of the MTP sites measured in the same
                 profile (draft 0 cold vs drafts 1/2 hot: router 0.43, moe_gate_up 0.38, attn_qkv 0.65, mtp_eh 0.78, head 0.8)
Both count only touches whose gap + the buffer's size fits the cap ("hits"); a site that already hits today (drafts
1/2) shows its saving although it is already in the measured time: compare configurations, not absolute savings.
"""
import argparse, json, sys

DRAM, IC, FLOOR, HOTF = 918.0, 2600.0, 5.4, 0.6
W_ROLES = {"gdn_qkvz", "attn_qkv", "gdn_out", "attn_out", "moe_gate_up", "moe_down", "lm_head", "gdn_ab"}


def group(s):
    """XTX_IC group of a site (None = not switchable)"""
    if s["phase"] not in ("verify", "decode", "lm-head"):
        return None if s["role"] != "gdn_replay" else "state"
    r = s["role"]
    if r in W_ROLES: return "w"
    if r == "router": return "router"
    if r.startswith("combine_norm_ab"): return "ab"
    if r == "gdn": return "state"
    return None


def key(s):
    r, l = s["role"], s["layer"]
    if r == "lm_head": return ("head" if s["phase"] in ("verify", "decode", "lm-head") else "draft_head", -1)
    if r == "gdn": return ("state", l)
    if r == "gdn_replay": return ("state_all", -1)
    if r == "attn": return ("kv", l)
    if r.startswith("combine_norm_ab"): return ("ab_next", l)
    return (r, l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prof"); ap.add_argument("--seg", default="round nd 3 h32k")
    ap.add_argument("--nt", default=""); ap.add_argument("--cap", type=float, default=100.0); ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    d = json.load(open(a.prof))
    nt = set(x for x in a.nt.split(",") if x)
    sites = [s for s in d["sites"] if s["seg"] == a.seg]
    if not sites: sys.exit(f"no sites for segment {a.seg!r}; segments: {sorted(set(s['seg'] for s in d['sites']))}")
    pos, touches, tot_alloc, tot_bytes, tot_us = 0.0, {}, 0.0, 0.0, 0.0
    for s in sites:
        b = s["bytes"] * s["per_call"] / 1e6
        us = s["us"]["p50"] * s["per_call"]
        alloc = (group(s) not in nt) if b > 0 else False
        k = key(s)
        touches.setdefault(k, []).append((pos, b, us, s["phase"], s["kernel"], alloc))
        if alloc: pos += b
        tot_bytes += b; tot_us += us
    T = pos  # allocating MB per call
    rows = []
    for k, ts in touches.items():
        b = sum(t[1] for t in ts); us = sum(t[2] for t in ts)
        own = max(t[1] for t in ts)
        # gap before touch i (cyclic): allocating MB since the end of the previous touch of the same buffer
        gaps = [ts[0][0] + T - ts[-1][0] - ts[-1][1] * ts[-1][5]] + [ts[i][0] - ts[i - 1][0] - ts[i - 1][1] * ts[i - 1][5] for i in range(1, len(ts))]
        hit = [g + own < a.cap and t[1] > 0 for g, t in zip(gaps, ts)]
        dist = min(gaps)
        sv_b = sum(t[1] * 1e6 * (1 / DRAM - 1 / IC) / 1e3 for t, h in zip(ts, hit) if h)
        sv_h = sum(HOTF * max(0.0, t[2] - max(FLOOR, t[1] * 1e6 / IC / 1e3)) for t, h in zip(ts, hit) if h and t[1] >= 0.25)
        rows.append((k, len(ts), b, us, dist, sum(hit), sv_b, sv_h, sorted(set(t[3] for t in ts))))
    print(f"segment {a.seg!r}: {len(sites)} sites, {tot_bytes:.0f} MB read+written per call, {T:.0f} MB allocating in the IC "
          f"(non-temporal groups: {','.join(sorted(nt)) or 'none'}), sum of p50 {tot_us:.0f} us")
    print(f"{'buffer':28} {'touch':>5} {'MB':>8} {'us':>8} {'mindist':>9} {'hits':>4} {'save B':>7} {'save H':>7}  phases")
    rows.sort(key=lambda r: -r[3])
    for k, n, b, us, dist, e, sb, sh, ph in rows[:a.top]:
        print(f"{k[0] + ('' if k[1] < 0 else ' L%d' % k[1]):28} {n:5d} {b:8.2f} {us:8.1f} {dist:9.1f} {e:4d} {sb:7.1f} {sh:7.1f}  {','.join(ph)}")
    el = [r for r in rows if r[5] > 0]
    nel = [r for r in rows if r[5] == 0 and r[2] > 0]
    def agg(rs): return sum(r[2] for r in rs), sum(r[3] for r in rs), sum(r[6] for r in rs), sum(r[7] for r in rs)
    eb, eu, es, eh = agg(el); nb, nu, ns, nh = agg(nel)
    print(f"buffers with IC hits (gap + size < {a.cap:.0f} MB): {len(el)}, {eb:.0f} MB, {eu:.0f} us measured; if all hit: "
          f"-{es:.0f} us (bytes model) .. -{eh:.0f} us (hot estimate)")
    print(f"never hit: {len(nel)} buffers, {nb:.0f} MB, {nu:.0f} us")
    # greedy: the best set of distinct buffers that fits in the cap if everything else were non-allocating
    cand = sorted([r for r in rows if r[2] > 0], key=lambda r: -(r[7] / max(r[2] / max(r[1], 1), 1e-3)))
    used, pick = 0.0, []
    for r in cand:
        sz = r[2] / max(r[1], 1) if r[0][0] not in ("state",) else r[2] / 2 / max(r[1], 1)
        if used + sz <= a.cap: used += sz; pick.append(r)
    print(f"best {a.cap:.0f} MB resident set by hot-estimate saving per MB ({len(pick)} buffers, {used:.0f} MB): "
          f"-{sum(r[6] for r in pick):.0f} .. -{sum(r[7] for r in pick):.0f} us per call; top: "
          + ", ".join(f"{r[0][0]}{'' if r[0][1] < 0 else ' L%d' % r[0][1]}" for r in pick[:12]))


if __name__ == "__main__":
    main()
